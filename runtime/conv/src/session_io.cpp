// runtime/conv/src/session_io.cpp - the session folder's threads (session_io.hpp has the design).
#include "saguaro/conv/session_io.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>

namespace saguaro::conv {

namespace {
constexpr size_t kBlock = 16u << 20;    // a write's unit: stop() waits for one at most
constexpr size_t kAhead = 128u << 20;   // card bytes held for the writer at most
using Clock = std::chrono::steady_clock;
}  // namespace

SessionIo::SessionIo(CardCopy copy, int readers, std::function<void(bool)> tap, std::function<void()> start)
    : copy_(std::move(copy)), tap_(std::move(tap)), start_(std::move(start)), readers_n_(std::max(1, readers)) {}

SessionIo::~SessionIo() {
    {
        std::lock_guard lk(mu_);
        end_ = true;
        for (auto& s : saves_) s->stop = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    for (std::thread& t : readers_) t.join();
}

void SessionIo::on_change(std::function<void()> f) {
    std::lock_guard lk(call_mu_);
    on_change_ = std::move(f);
}

void SessionIo::tell() {
    {
        std::lock_guard lk(mu_);   // (a waiter between its check and its wait hears it)
    }
    cv_.notify_all();
    std::lock_guard lk(call_mu_);
    if (on_change_) on_change_();
}

void SessionIo::save(std::shared_ptr<Save> s) {
    {
        std::lock_guard lk(mu_);
        saves_.push_back(std::move(s));
        if (!writer_.joinable()) writer_ = std::thread([this] { writer(); });
    }
    cv_.notify_all();
}

void SessionIo::fetch(std::shared_ptr<Fetch> f) {
    {
        std::lock_guard lk(mu_);
        fetches_.push_back(std::move(f));
        if ((int) readers_.size() < readers_n_) readers_.emplace_back([this] { reader(); });
    }
    cv_.notify_all();
}

size_t SessionIo::feed(size_t budget) {
    size_t given = 0;
    while (given < budget) {
        std::shared_ptr<Save> s;
        std::vector<uint8_t> b;
        {
            std::lock_guard lk(mu_);
            if (saves_.empty() || saves_.front()->stop || saves_.front()->fed_bytes >= kAhead) break;
            s = saves_.front();
            if (!spare_.empty()) b = std::move(spare_.back()), spare_.pop_back();
        }
        const size_t want = std::min(kBlock, budget - given);
        b.resize(want);
        size_t got = 0;
        bool ok = true;
        while (ok && got < want && s->piece < s->pieces.size()) {
            const Piece& p = s->pieces[s->piece];
            const size_t k = p.dev < 0 ? 0 : std::min(want - got, p.n - s->at);
            if (k) ok = copy_(b.data() + got, static_cast<const uint8_t*>(p.src) + s->at, p.dev, k);
            got += k;
            s->at += k;
            if (p.dev < 0 || s->at == p.n) ++s->piece, s->at = 0;
        }
        if (!got && ok) break;   // (all of it is over)
        b.resize(got);
        {
            std::lock_guard lk(mu_);
            if (!ok) {
                s->err = "conv: the copy from the card failed";
                s->stop = true;
            } else {
                s->fed_bytes += got;
                s->fed.push_back(std::move(b));
            }
        }
        cv_.notify_all();
        given += got;
        if (!ok) break;
    }
    return given;
}

void SessionIo::stop(Save& s) {
    std::unique_lock lk(mu_);
    s.stop = true;
    if (s.state == IoState::queued) {   // (never behind another file's write)
        saves_.erase(std::find_if(saves_.begin(), saves_.end(), [&](const auto& x) { return x.get() == &s; }));
        s.state = IoState::stopped;
        return;
    }
    cv_.notify_all();
    cv_.wait(lk, [&] { return s.state != IoState::queued && s.state != IoState::running; });
}

void SessionIo::wait_change(double seconds) {
    std::unique_lock lk(mu_);
    cv_.wait_for(lk, std::chrono::duration<double>(seconds));
}

uint64_t SessionIo::owed() const {
    std::lock_guard lk(mu_);
    uint64_t n = 0;
    for (const auto& s : saves_) n += s->bytes - std::min<uint64_t>(s->bytes, s->written);
    return n;
}

bool SessionIo::writing() const {
    std::lock_guard lk(mu_);
    return !saves_.empty();
}

void SessionIo::writer() {
    if (start_) start_();
    std::unique_lock lk(mu_);
    for (;;) {
        if (end_) {
            for (auto& s : saves_) s->state = IoState::stopped;
            return;
        }
        if (saves_.empty()) {
            cv_.wait(lk);
            continue;
        }
        const std::shared_ptr<Save> s = saves_.front();
        s->state = IoState::running;
        lk.unlock();
        run(*s);
        lk.lock();
        for (auto& b : s->fed)
            if (spare_.size() < kAhead / kBlock) spare_.push_back(std::move(b));
        s->fed.clear();
        saves_.pop_front();
        if (saves_.empty()) spare_.clear();   // (no memory held while nothing is written)
        lk.unlock();
        tell();
        lk.lock();
    }
}

void SessionIo::run(Save& s) {
    namespace fs = std::filesystem;
    const std::string tmp = s.path + ".part";
    std::error_code ec;
    double busy_s = 0;
    bool ok = true;
    try {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        auto put = [&](const uint8_t* p, size_t n) {
            for (size_t at = 0; at < n && ok && !s.stop;) {
                const size_t k = std::min(n - at, kBlock);
                if (tap_) tap_(true);
                const auto t0 = Clock::now();
                ok = (bool) o.write(reinterpret_cast<const char*>(p) + at, (std::streamsize) k);
                busy_s += std::chrono::duration<double>(Clock::now() - t0).count();
                at += k;
                s.written += k;
            }
        };
        std::vector<uint8_t> cur;   // the card bytes being written
        size_t cur_at = 0;
        for (const Piece& p : s.pieces) {
            if (!ok || s.stop) break;
            if (p.dev < 0) {
                put(p.src ? static_cast<const uint8_t*>(p.src) : p.own.data(), p.n);
                continue;
            }
            for (size_t left = p.n; left && ok && !s.stop;) {
                if (cur_at == cur.size()) {
                    std::unique_lock lk(mu_);
                    if (!cur.empty() && spare_.size() < kAhead / kBlock) spare_.push_back(std::move(cur));
                    cur.clear(), cur_at = 0;
                    if (s.fed_bytes < kAhead / 2 && !s.stop) {   // (before it runs dry)
                        lk.unlock();
                        tell();
                        lk.lock();
                    }
                    cv_.wait(lk, [&] { return !s.fed.empty() || s.stop; });
                    if (s.stop) break;
                    cur = std::move(s.fed.front());
                    s.fed.pop_front();
                    s.fed_bytes -= cur.size();
                    continue;
                }
                const size_t k = std::min(left, cur.size() - cur_at);
                put(cur.data() + cur_at, k);
                cur_at += k;
                left -= k;
            }
        }
        const auto t0 = Clock::now();
        o.close();   // (the last flush's failure counts too)
        busy_s += std::chrono::duration<double>(Clock::now() - t0).count();
        ok = ok && !o.fail();
    } catch (const std::exception&) {
        ok = false;
    }
    if (ok && !s.stop) {
        fs::rename(tmp, s.path, ec);
        if (!ec) {
            if (!s.old.empty() && s.old != s.path) fs::remove(s.old, ec);
            if (s.bytes >= kBlock && busy_s > 0) {
                const double now = (double) s.bytes / busy_s, was = rate_;
                rate_ = was > 0 ? 0.5 * (was + now) : now;
            }
            s.state = IoState::done;
            return;
        }
        ok = false;
    }
    fs::remove(tmp, ec);
    if (ok && s.err.empty()) {
        s.state = IoState::stopped;
        return;
    }
    if (s.err.empty()) s.err = "conv: writing " + tmp + " failed";
    s.state = IoState::failed;
}

void SessionIo::reader() {
    if (start_) start_();
    std::unique_lock lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return end_ || !fetches_.empty(); });
        if (end_) return;
        const std::shared_ptr<Fetch> f = std::move(fetches_.front());
        fetches_.pop_front();
        f->state = IoState::running;
        lk.unlock();
        bool ok = false;
        try {
            if (tap_) tap_(false);
            const auto t0 = Clock::now();
            ok = f->read(f->err);
            f->ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        } catch (const std::exception& e) {
            f->err = std::string("conv: ") + e.what();
        }
        f->state = ok ? IoState::done : IoState::failed;
        tell();
        lk.lock();
    }
}

}  // namespace saguaro::conv
