// models/glimmer/vision/glm_proc.cpp - the vision program's child process (gl-pictures-141 step 1).
//
// POSIX: posix_spawnp + two pipes (the child's stderr is this process's - the program's warnings land in
// the host's log, as QFN's reader's do in the server's).  Windows: CreateProcess + two anonymous pipes
// (the child's stderr is inherited too).  Lines are read a byte at a time: the protocol is one line per
// command and the program flushes after each (strata_vision.cpp's rule), so latency is the program's own.
#include "glimmer/vision/glm_proc.hpp"

#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <poll.h>
#include <fcntl.h>
#include <sched.h>
#include <spawn.h>
#include <unistd.h>
#include <sys/wait.h>
#include <csignal>
#include <signal.h>
#include <cerrno>
#include <cstring>
extern char** environ;
#endif

#ifndef _WIN32
extern char** environ;
#endif

namespace glimmer::vision {

ProcEnv one_card_env(int dev) {
    if (dev < 0) return {};
    auto entry = [&](const char* list) {
        if (!list || !*list) return std::to_string(dev);
        std::string rest = list;
        for (int i = 0; i < dev; ++i) {
            const size_t comma = rest.find(',');
            if (comma == std::string::npos) return std::string(list);   // (not this process's numbering: as it is)
            rest = rest.substr(comma + 1);
        }
        return rest.substr(0, rest.find(','));
    };
    const char *cuda = std::getenv("CUDA_VISIBLE_DEVICES"), *hip = std::getenv("HIP_VISIBLE_DEVICES");
    return {{"CUDA_VISIBLE_DEVICES", entry(cuda)}, {"HIP_VISIBLE_DEVICES", entry(hip && *hip ? hip : cuda)}};
}

namespace {
// This process's settings but `without`, with `env`'s in their place, "NAME=value" each.
std::vector<std::string> merged_env(const char* const* own, const ProcEnv& env, const std::string& without) {
    std::vector<std::string> out;
    for (; own && *own; ++own) {
        const std::string e = *own;
        bool replaced = !without.empty() && e.rfind(without + "=", 0) == 0;
        for (const auto& [name, value] : env) replaced |= e.rfind(name + "=", 0) == 0;
        if (!replaced) out.push_back(e);
    }
    for (const auto& [name, value] : env) out.push_back(name + "=" + value);
    return out;
}
}  // namespace

#ifdef _WIN32

VisionProc::~VisionProc() { stop(); }

bool VisionProc::start(const std::vector<std::string>& args, std::string& err, const ProcEnv& env, const std::string& without) {
    stop();
    if (args.empty() || args[0].empty()) {
        err = "no program";
        return false;
    }
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE in_read = nullptr, in_write = nullptr, out_read = nullptr, out_write = nullptr;
    if (!CreatePipe(&out_read, &out_write, &sa, 0) || !CreatePipe(&in_read, &in_write, &sa, 0)) {
        err = "the pipes could not be created (error " + std::to_string((long) GetLastError()) + ")";
        if (out_read) CloseHandle(out_read);
        if (out_write) CloseHandle(out_write);
        if (in_read) CloseHandle(in_read);
        if (in_write) CloseHandle(in_write);
        return false;
    }
    // (review N1) only the two ends the child takes as its std handles stay inheritable: CreateProcessA
    // with bInheritHandles=TRUE hands the child duplicates of every inheritable handle in this process,
    // and the child's duplicate of the parent's write end (in_write) would keep the stdin pipe's write
    // end alive after stop() closes its own - the child's getline would never see the EOF the
    // QUIT-then-close cleanup relies on (and the duplicate of out_read would hold the output pipe's
    // read end).  The parent keeps out_read and in_write for itself; they need no inheritance.
    SetHandleInformation(in_write, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
    // the command line: every argument quoted (a path with a space survives; the program's own quoting)
    std::string cmd;
    for (const std::string& a : args) {
        if (!cmd.empty()) cmd += " ";
        cmd += "\"" + a + "\"";
    }
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_read;
    si.hStdOutput = out_write;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);   // the program's warnings are this process's (POSIX's rule too)
    std::string block;   // (every setting ends in a NUL, the block in one more)
    if (!env.empty() || !without.empty()) {
        for (const std::string& e : merged_env(_environ, env, without)) block += e + '\0';
        block += '\0';
    }
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, block.empty() ? nullptr : block.data(), nullptr, &si, &pi)) {
        err = "the program could not start (error " + std::to_string((long) GetLastError()) + ")";
        CloseHandle(out_read);
        CloseHandle(out_write);
        CloseHandle(in_read);
        CloseHandle(in_write);
        return false;
    }
    CloseHandle(out_write);   // the parent keeps the read end only
    CloseHandle(in_read);
    h_proc_ = pi.hProcess;
    h_in_ = in_write;
    h_out_ = out_read;
    CloseHandle(pi.hThread);
    running_ = true;
    return true;
}

bool VisionProc::readline(std::string& line, std::string& err, const std::atomic<bool>* abandon) {
    line.clear();
    if (!h_out_) {
        err = "the vision program is not running";
        return false;
    }
    char c = 0;
    DWORD got = 0;
    while (true) {
        for (DWORD ready = 0; abandon && PeekNamedPipe((HANDLE) h_out_, nullptr, 0, nullptr, &ready, nullptr) && !ready;) {
            if (abandon->load()) {
                err = "the encode was abandoned";
                return false;
            }
            Sleep(10);
        }
        if (!ReadFile((HANDLE) h_out_, &c, 1, &got, nullptr) || got == 0) {
            const DWORD e = GetLastError();
            if (line.empty()) {
                err = e == ERROR_BROKEN_PIPE ? "the vision program ended"
                                             : "the vision program's answer could not be read (error " +
                                                   std::to_string((long) e) + ")";
                return false;
            }
            break;   // a last line without its newline
        }
        if (c == '\n') break;
        if (c != '\r') line.push_back(c);
        if (line.size() > 65536) {
            err = "the vision program's answer is too long";
            return false;
        }
    }
    return true;
}

bool VisionProc::writeline(const std::string& line, std::string& err) {
    if (!h_in_) {
        err = "the vision program is not running";
        return false;
    }
    const std::string full = line + "\n";
    size_t off = 0;
    while (off < full.size()) {
        DWORD wrote = 0;
        if (!WriteFile((HANDLE) h_in_, full.data() + off, (DWORD) (full.size() - off), &wrote, nullptr) || wrote == 0) {
            err = "the vision program ended";
            return false;
        }
        off += wrote;
    }
    return true;
}

void VisionProc::stop(bool now) {
    if (!running_) return;
    running_ = false;
    HANDLE proc = (HANDLE) h_proc_;
    // QUIT, then stdin closed: the program's read loop ends on EOF and it cleans up (strata_vision.cpp's exit)
    if (h_in_) {
        DWORD wrote = 0;
        WriteFile((HANDLE) h_in_, "QUIT\n", 5, &wrote, nullptr);
        CloseHandle((HANDLE) h_in_);
        h_in_ = nullptr;
    }
    if (proc) {
        if (WaitForSingleObject(proc, now ? 0 : 2000) == WAIT_TIMEOUT) {
            TerminateProcess(proc, 1);
            WaitForSingleObject(proc, 1000);
        }
        CloseHandle(proc);
    }
    if (h_out_) {
        CloseHandle((HANDLE) h_out_);
        h_out_ = nullptr;
    }
    h_proc_ = nullptr;
}

bool VisionProc::alive() {
    return running_ && h_proc_ && WaitForSingleObject((HANDLE) h_proc_, 0) == WAIT_TIMEOUT;
}

#else   // POSIX

VisionProc::~VisionProc() { stop(); }

bool VisionProc::start(const std::vector<std::string>& args, std::string& err, const ProcEnv& env, const std::string& without) {
    stop();
    if (args.empty() || args[0].empty()) {
        err = "no program";
        return false;
    }
    int in_pipe[2] = {-1, -1}, out_pipe[2] = {-1, -1};
    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) {
        err = std::string("the pipes could not be created (") + strerror(errno) + ")";
        if (in_pipe[0] >= 0) close(in_pipe[0]);
        if (in_pipe[1] >= 0) close(in_pipe[1]);
        if (out_pipe[0] >= 0) close(out_pipe[0]);
        if (out_pipe[1] >= 0) close(out_pipe[1]);
        return false;
    }
    // Never fork(): Linux copies a process's pinned pages at the fork, and the host pins its expert RAM (20 GiB: 26 s).
    for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1]}) fcntl(fd, F_SETFD, FD_CLOEXEC);
    std::vector<char*> argv, envp;
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    const std::vector<std::string> settings = merged_env(environ, env, without);
    for (const std::string& e : settings) envp.push_back(const_cast<char*>(e.c_str()));
    envp.push_back(nullptr);
    posix_spawn_file_actions_t io;
    posix_spawn_file_actions_init(&io);
    posix_spawn_file_actions_adddup2(&io, in_pipe[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&io, out_pipe[1], STDOUT_FILENO);
    pid_t pid = -1;
#if defined(__linux__)   // the program inherits this thread's CPUs, and the host's threads may be held to one core
    cpu_set_t own, all;
    CPU_ZERO(&all);
    for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &all);   // (the kernel keeps the CPUs the process may use)
    const bool held = sched_getaffinity(0, sizeof own, &own) == 0 && sched_setaffinity(0, sizeof all, &all) == 0;
#endif
    const int rc = posix_spawnp(&pid, args[0].c_str(), &io, nullptr, argv.data(), envp.data());
#if defined(__linux__)
    if (held) (void) sched_setaffinity(0, sizeof own, &own);
#endif
    posix_spawn_file_actions_destroy(&io);
    if (rc != 0) {
        err = std::string("the program could not start (") + strerror(rc) + ")";
        close(in_pipe[0]);
        close(in_pipe[1]);
        close(out_pipe[0]);
        close(out_pipe[1]);
        return false;
    }
#if defined(SIGPIPE)
    // A program that already ended must not end this process with SIGPIPE when stop() writes its QUIT to
    // the closed pipe - the engines' rule for the same shape (src/program/generate.cpp:1120-1125: "a server
    // that is already gone must not end it with SIGPIPE when it writes its last lines"); the write below
    // then fails as EPIPE and the callers say so by name.  The first child keeps the default (execvp
    // resets handled signals; only ignored ones would survive, and this is the parent's write side); a
    // restarted child inherits this SIG_IGN (the disposition is process-wide from the first start on, and
    // execvp preserves ignored signals) - harmless in effect: its writes then fail as EPIPE too, and its
    // stdin's EOF ends its loop.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    close(in_pipe[0]);
    close(out_pipe[1]);
    pid_ = pid;
    in_fd_ = in_pipe[1];
    out_fd_ = out_pipe[0];
    running_ = true;
    return true;
}

bool VisionProc::readline(std::string& line, std::string& err, const std::atomic<bool>* abandon) {
    line.clear();
    if (out_fd_ < 0) {
        err = "the vision program is not running";
        return false;
    }
    char c = 0;
    while (true) {
        for (pollfd p{out_fd_, POLLIN, 0}; abandon && ::poll(&p, 1, 20) <= 0;)
            if (abandon->load()) {
                err = "the encode was abandoned";
                return false;
            }
        const ssize_t n = ::read(out_fd_, &c, 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("the vision program's answer could not be read (") + strerror(errno) + ")";
            return false;
        }
        if (n == 0) {
            if (line.empty()) {
                err = "the vision program ended";
                return false;
            }
            break;   // a last line without its newline
        }
        if (c == '\n') break;
        if (c != '\r') line.push_back(c);
        if (line.size() > 65536) {
            err = "the vision program's answer is too long";
            return false;
        }
    }
    return true;
}

bool VisionProc::writeline(const std::string& line, std::string& err) {
    if (in_fd_ < 0) {
        err = "the vision program is not running";
        return false;
    }
    const std::string full = line + "\n";
    size_t off = 0;
    while (off < full.size()) {
        const ssize_t n = ::write(in_fd_, full.data() + off, full.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "the vision program ended";
            return false;
        }
        off += (size_t) n;
    }
    return true;
}

void VisionProc::stop(bool now) {
    if (!running_) return;
    running_ = false;
    // QUIT, then stdin closed: the program's read loop ends on EOF and it cleans up (strata_vision.cpp's exit)
    if (in_fd_ >= 0) {
        const std::string q = "QUIT\n";
        ssize_t ignored = ::write(in_fd_, q.data(), q.size());
        (void) ignored;
        close(in_fd_);
        in_fd_ = -1;
    }
    if (pid_ > 0) {
        bool gone = false;
        for (int i = 0; i < 200 && !gone && !now; ++i) {   // up to ~2 s for a clean exit
            int st = 0;
            const pid_t w = waitpid(pid_, &st, WNOHANG);
            gone = w == pid_ || w < 0;
            if (!gone) usleep(10 * 1000);
        }
        if (!gone) {
            kill(pid_, SIGKILL);
            int st = 0;
            waitpid(pid_, &st, 0);
        }
        pid_ = -1;
    }
    if (out_fd_ >= 0) {
        close(out_fd_);
        out_fd_ = -1;
    }
}

bool VisionProc::alive() {
    if (!running_ || pid_ <= 0) return false;
    int st = 0;   // (kill(pid, 0) finds a program that ended and was not waited for)
    const pid_t w = waitpid(pid_, &st, WNOHANG);
    if (w == 0 || (w < 0 && errno == EINTR)) return true;
    pid_ = -1;
    return false;
}

#endif

}  // namespace glimmer::vision