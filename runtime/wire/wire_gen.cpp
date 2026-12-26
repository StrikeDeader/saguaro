// runtime/wire/wire_gen.cpp - the wire codecs, generated from wire/schema.toml.
//
// GENERATED - do not edit by hand:  python3 tools/wire/gen.py   (--check verifies it against wire/schema.toml)
//
// The framing, the minimal JSON and every message's encoder/decoder.  See wire_gen.hpp.
#include "wire_gen.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace saguaro::wire {
namespace {


// ---- little-endian frame primitives ----
void put_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t) (v & 0xFF));
    out.push_back((uint8_t) ((v >> 8) & 0xFF));
}

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    put_u16(out, (uint16_t) (v & 0xFFFF));
    put_u16(out, (uint16_t) ((v >> 16) & 0xFFFF));
}

void put_i32(std::vector<uint8_t>& out, int32_t v) { put_u32(out, (uint32_t) v); }

uint16_t read_u16(const uint8_t* p) { return (uint16_t) (p[0] | ((uint16_t) p[1] << 8)); }

uint32_t read_u32(const uint8_t* p) {
    return (uint32_t) read_u16(p) | ((uint32_t) read_u16(p + 2) << 16);
}

// ---- a minimal JSON: only what a wire header needs - objects of scalars and arrays of ints ----
struct Json {
    enum class T { Null, Bool, Int, Real, Str, Arr, Obj };
    T t = T::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;   // order kept (the codecs write in schema order)
};

class JsonParse {
public:
    explicit JsonParse(const std::string& s) : s_(s) {}
    Json parse() {
        skip_ws();
        Json v = value();
        skip_ws();
        if (pos_ != s_.size()) fail("trailing characters after the value");
        return v;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const std::string& m) const { throw wire_error("json: " + m); }
    void skip_ws() { while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_; }
    char peek() { if (pos_ >= s_.size()) fail("unexpected end of json"); return s_[pos_]; }
    char get() { if (pos_ >= s_.size()) fail("unexpected end of json"); return s_[pos_++]; }
    void lit(const char* w) {
        const size_t n = std::strlen(w);
        if (s_.compare(pos_, n, w) != 0) fail(std::string("expected ") + w);
        pos_ += n;
    }

    Json value() {
        switch (peek()) {
            case '{': return object();
            case '[': return array();
            case '"': { Json v; v.t = Json::T::Str; v.s = string(); return v; }
            case 't': lit("true");  { Json v; v.t = Json::T::Bool; v.b = true;  return v; }
            case 'f': lit("false"); { Json v; v.t = Json::T::Bool; v.b = false; return v; }
            case 'n': lit("null");  return Json{};
            default:  return number();
        }
    }

    Json object() {
        expect('{');
        Json v; v.t = Json::T::Obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return v; }
        for (;;) {
            skip_ws();
            if (peek() != '"') fail("object key is not a string");
            std::string k = string();
            skip_ws();
            expect(':');
            v.obj.emplace_back(std::move(k), value());
            skip_ws();
            const char c = get();
            if (c == ',') continue;
            if (c == '}') return v;
            fail("expected ',' or '}' in object");
            return v;
        }
    }

    Json array() {
        expect('[');
        Json v; v.t = Json::T::Arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return v; }
        for (;;) {
            skip_ws();
            v.arr.push_back(value());
            skip_ws();
            const char c = get();
            if (c == ',') continue;
            if (c == ']') return v;
            fail("expected ',' or ']' in array");
            return v;
        }
    }

    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            const char c = get();
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }
            const char e = get();
            switch (e) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 1 < s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        const unsigned lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else cp = 0xFFFD;
                    } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape in string");
            }
        }
    }

    unsigned hex4() {
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = get();
            v <<= 4;
            if (c >= '0' && c <= '9') v |= unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') v |= unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= unsigned(c - 'A' + 10);
            else fail("bad \\u escape");
        }
        return v;
    }

    Json number() {
        const size_t start = pos_;
        if (peek() == '-' || peek() == '+') ++pos_;
        bool real = false;
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c >= '0' && c <= '9') { ++pos_; continue; }
            if (c == '.' || c == 'e' || c == 'E') { real = true; ++pos_; continue; }
            if ((c == '+' || c == '-') && (s_[pos_ - 1] == 'e' || s_[pos_ - 1] == 'E')) { ++pos_; continue; }
            break;
        }
        const std::string text = s_.substr(start, pos_ - start);
        if (text.empty() || text == "-" || text == "+") fail("bad number");
        Json v;
        if (real) {
            v.t = Json::T::Real;
            v.d = std::strtod(text.c_str(), nullptr);
        } else {
            v.t = Json::T::Int;
            v.i = std::strtoll(text.c_str(), nullptr, 10);
        }
        return v;
    }

    static void append_utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) {
            out += char(cp);
        } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

    void expect(char c) { if (get() != c) fail(std::string("expected '") + c + "'"); }
};

// ---- value makers and serialization ----
Json jmk_i(int64_t v) { Json j; j.t = Json::T::Int; j.i = v; return j; }
Json jmk_d(double v) { Json j; j.t = Json::T::Real; j.d = v; return j; }
Json jmk_b(bool v) { Json j; j.t = Json::T::Bool; j.b = v; return j; }
Json jmk_s(const std::string& v) { Json j; j.t = Json::T::Str; j.s = v; return j; }
Json jmk_arr(const std::vector<Json>& items) { Json j; j.t = Json::T::Arr; j.arr = items; return j; }
Json jmk_obj() { Json j; j.t = Json::T::Obj; return j; }

std::string dump(const Json& v) {
    switch (v.t) {
        case Json::T::Null: return "null";
        case Json::T::Bool: return v.b ? "true" : "false";
        case Json::T::Int:  return std::to_string(v.i);
        case Json::T::Real: {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.17g", v.d);
            return buf;
        }
        case Json::T::Str: {
            std::string out = "\"";
            for (const char c : v.s) {
                const unsigned char u = (unsigned char) c;
                switch (c) {
                    case '"':  out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\b': out += "\\b";  break;
                    case '\f': out += "\\f";  break;
                    case '\n': out += "\\n";  break;
                    case '\r': out += "\\r";  break;
                    case '\t': out += "\\t";  break;
                    default:
                        if (u < 0x20) {
                            char esc[8];
                            std::snprintf(esc, sizeof esc, "\\u%04X", u);
                            out += esc;
                        } else {
                            out += c;
                        }
                }
            }
            return out + "\"";
        }
        case Json::T::Arr: {
            std::string out = "[";
            for (size_t k = 0; k < v.arr.size(); ++k) {
                if (k) out += ",";
                out += dump(v.arr[k]);
            }
            return out + "]";
        }
        case Json::T::Obj: {
            std::string out = "{";
            for (size_t k = 0; k < v.obj.size(); ++k) {
                if (k) out += ",";
                out += dump(jmk_s(v.obj[k].first)) + ":" + dump(v.obj[k].second);
            }
            return out + "}";
        }
    }
    return "null";
}

// ---- field extraction (throws wire_error on a wrong type or a missing required field) ----
const Json* jget(const Json& o, const char* k) {
    for (const auto& kv : o.obj) if (kv.first == k) return &kv.second;
    return nullptr;
}

int64_t jnum(const Json& v, const char* k) {
    if (v.t != Json::T::Int) throw wire_error(std::string("field '") + k + "' is not an integer");
    return v.i;
}

double jreal(const Json& v, const char* k) {
    if (v.t == Json::T::Int) return (double) v.i;
    if (v.t != Json::T::Real) throw wire_error(std::string("field '") + k + "' is not a number");
    return v.d;
}

bool jbool(const Json& v, const char* k) {
    if (v.t != Json::T::Bool) throw wire_error(std::string("field '") + k + "' is not a bool");
    return v.b;
}

std::string jstr(const Json& v, const char* k) {
    if (v.t != Json::T::Str) throw wire_error(std::string("field '") + k + "' is not a string");
    return v.s;
}

Value jval(const Json& v, const char* k) {
    Value out;
    switch (v.t) {
        case Json::T::Int:  out.t = Value::T::Int;  out.i = v.i; break;
        case Json::T::Real: out.t = Value::T::Real; out.d = v.d; break;
        case Json::T::Bool: out.t = Value::T::Bool; out.b = v.b; break;
        case Json::T::Str:  out.t = Value::T::Str;  out.s = v.s; break;
        default: throw wire_error(std::string("k=v value '") + k + "' is not a scalar");
    }
    return out;
}

Json jval_out(const Value& v) {
    switch (v.t) {
        case Value::T::Int:  return jmk_i(v.i);
        case Value::T::Real: return jmk_d(v.d);
        case Value::T::Bool: return jmk_b(v.b);
        case Value::T::Str:  return jmk_s(v.s);
    }
    return Json{};
}

// ---- the TOKEN frame's fixed binary header {u32 req, u16 n, u16 flags} + n x i32 ----
std::vector<uint8_t> token_frame_as(uint8_t kind, uint32_t req, const std::vector<int32_t>& tokens,
                                    uint16_t flags) {
    std::vector<uint8_t> out;
    out.reserve(13 + tokens.size() * 4);
    put_u32(out, (uint32_t) (9 + tokens.size() * 4));
    out.push_back(kind);
    put_u32(out, req);
    put_u16(out, (uint16_t) tokens.size());
    put_u16(out, flags);
    for (const int32_t t : tokens) put_i32(out, t);
    return out;
}


// ---- token (kind 1, engine->server) ----
std::vector<uint8_t> encode_token_impl(const Token& m) {
    return token_frame_as(Token::msg_kind, m.req, m.tokens, m.flags);
}
Token decode_token_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Token::msg_kind) throw wire_error("decode_token: kind " + std::to_string(h.kind) + " is not token's");
    Token m;
    m.req = h.req;
    m.flags = h.flags;
    m.tokens.resize(h.n);
    for (size_t k = 0; k < h.n; ++k) {
        int32_t v;
        std::memcpy(&v, h.payload.data() + k * 4, 4);
        m.tokens[k] = v;
    }
    return m;
}
// ---- batch_token (kind 2, engine->server) ----
std::vector<uint8_t> encode_batch_token_impl(const BatchToken& m) {
    return token_frame_as(BatchToken::msg_kind, m.req, m.tokens, m.flags);
}
BatchToken decode_batch_token_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != BatchToken::msg_kind) throw wire_error("decode_batch_token: kind " + std::to_string(h.kind) + " is not batch_token's");
    BatchToken m;
    m.req = h.req;
    m.flags = h.flags;
    m.tokens.resize(h.n);
    for (size_t k = 0; k < h.n; ++k) {
        int32_t v;
        std::memcpy(&v, h.payload.data() + k * 4, 4);
        m.tokens[k] = v;
    }
    return m;
}
// ---- hello (kind 3, engine->server) ----
std::vector<uint8_t> encode_hello_impl(const Hello& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"proto", jmk_i((int64_t) m.proto)});
        o.obj.push_back(std::pair<std::string, Json>{"schema_hash", jmk_s(m.schema_hash)});
        o.obj.push_back(std::pair<std::string, Json>{"family", jmk_s(m.family)});
        o.obj.push_back(std::pair<std::string, Json>{"version", jmk_s(m.version)});
        o.obj.push_back(std::pair<std::string, Json>{"build_stamp", jmk_s(m.build_stamp)});
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : m.caps) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"caps", ko});
        }
    return finish_frame(Hello::msg_kind, dump(o), payload);
}
Hello decode_hello_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Hello::msg_kind) throw wire_error("decode_hello: kind " + std::to_string(h.kind) + " is not hello's");
    Hello m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_hello: the header is not an object");
    {
        const Json* p = jget(o, "proto");
        if (p == nullptr) throw wire_error("hello: missing field 'proto'");
        const Json& v = *p;
        m.proto = jnum(v, "proto");
    }
    {
        const Json* p = jget(o, "schema_hash");
        if (p == nullptr) throw wire_error("hello: missing field 'schema_hash'");
        const Json& v = *p;
        m.schema_hash = jstr(v, "schema_hash");
    }
    {
        const Json* p = jget(o, "family");
        if (p == nullptr) throw wire_error("hello: missing field 'family'");
        const Json& v = *p;
        m.family = jstr(v, "family");
    }
    {
        const Json* p = jget(o, "version");
        if (p == nullptr) throw wire_error("hello: missing field 'version'");
        const Json& v = *p;
        m.version = jstr(v, "version");
    }
    {
        const Json* p = jget(o, "build_stamp");
        if (p == nullptr) throw wire_error("hello: missing field 'build_stamp'");
        const Json& v = *p;
        m.build_stamp = jstr(v, "build_stamp");
    }
    {
        const Json* p = jget(o, "caps");
        if (p == nullptr) throw wire_error("hello: missing field 'caps'");
        const Json& v = *p;
        m.caps = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("hello.caps: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
    }
    return m;
}
// ---- hello_ack (kind 4, server->engine) ----
std::vector<uint8_t> encode_hello_ack_impl(const HelloAck& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"proto", jmk_i((int64_t) m.proto)});
        o.obj.push_back(std::pair<std::string, Json>{"schema_hash", jmk_s(m.schema_hash)});
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : m.settings) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"settings", ko});
        }
    return finish_frame(HelloAck::msg_kind, dump(o), payload);
}
HelloAck decode_hello_ack_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != HelloAck::msg_kind) throw wire_error("decode_hello_ack: kind " + std::to_string(h.kind) + " is not hello_ack's");
    HelloAck m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_hello_ack: the header is not an object");
    {
        const Json* p = jget(o, "proto");
        if (p == nullptr) throw wire_error("hello_ack: missing field 'proto'");
        const Json& v = *p;
        m.proto = jnum(v, "proto");
    }
    {
        const Json* p = jget(o, "schema_hash");
        if (p == nullptr) throw wire_error("hello_ack: missing field 'schema_hash'");
        const Json& v = *p;
        m.schema_hash = jstr(v, "schema_hash");
    }
    {
        const Json* p = jget(o, "settings");
        if (p == nullptr) throw wire_error("hello_ack: missing field 'settings'");
        const Json& v = *p;
        m.settings = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("hello_ack.settings: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
    }
    return m;
}
// ---- gen (kind 20, server->engine) ----
std::vector<uint8_t> encode_gen_impl(const Gen& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"max_new", jmk_i((int64_t) m.max_new)});
    if (m.rank) {
        o.obj.push_back(std::pair<std::string, Json>{"rank", jmk_i((int64_t) *m.rank)});
    }
    if (m.sampling) {
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : *m.sampling) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"sampling", ko});
        }
    }
    if (m.conv) {
        o.obj.push_back(std::pair<std::string, Json>{"conv", jmk_i((int64_t) *m.conv)});
    }
    if (m.gt) {
        o.obj.push_back(std::pair<std::string, Json>{"gt", jmk_i((int64_t) *m.gt)});
    }
    {
        for (const int32_t x : m.tokens) put_i32(payload, x);
        o.obj.push_back(std::pair<std::string, Json>{"bin", jmk_i((int64_t) payload.size())});
    }
    return finish_frame(Gen::msg_kind, dump(o), payload);
}
Gen decode_gen_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Gen::msg_kind) throw wire_error("decode_gen: kind " + std::to_string(h.kind) + " is not gen's");
    Gen m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_gen: the header is not an object");
    {
        const Json* p = jget(o, "max_new");
        if (p == nullptr) throw wire_error("gen: missing field 'max_new'");
        const Json& v = *p;
        m.max_new = jnum(v, "max_new");
    }
    {
        const Json* p = jget(o, "rank");
        if (p != nullptr) {
            const Json& v = *p;
            m.rank = jnum(v, "rank");
        }
    }
    {
        const Json* p = jget(o, "sampling");
        if (p != nullptr) {
            const Json& v = *p;
            m.sampling = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("gen.sampling: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
        }
    }
    {
        const Json* p = jget(o, "conv");
        if (p != nullptr) {
            const Json& v = *p;
            m.conv = jnum(v, "conv");
        }
    }
    {
        const Json* p = jget(o, "gt");
        if (p != nullptr) {
            const Json& v = *p;
            m.gt = jnum(v, "gt");
        }
    }
    {
        const Json* bin = jget(o, "bin");
        if (bin != nullptr && jnum(*bin, "bin") != (int64_t) h.payload.size())
            throw wire_error("gen.bin: the header's bin does not match the payload");
        m.tokens.resize(h.payload.size() / 4);
        for (size_t k = 0; k < m.tokens.size(); ++k) {
            int32_t v;
            std::memcpy(&v, h.payload.data() + k * 4, 4);
            m.tokens[k] = v;
        }
    }
    return m;
}
// ---- geni (kind 21, server->engine) ----
std::vector<uint8_t> encode_geni_impl(const Geni& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"max_new", jmk_i((int64_t) m.max_new)});
    if (m.rank) {
        o.obj.push_back(std::pair<std::string, Json>{"rank", jmk_i((int64_t) *m.rank)});
    }
        o.obj.push_back(std::pair<std::string, Json>{"file", jmk_s(m.file)});
    if (m.sampling) {
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : *m.sampling) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"sampling", ko});
        }
    }
    if (m.conv) {
        o.obj.push_back(std::pair<std::string, Json>{"conv", jmk_i((int64_t) *m.conv)});
    }
    if (m.gt) {
        o.obj.push_back(std::pair<std::string, Json>{"gt", jmk_i((int64_t) *m.gt)});
    }
    {
        for (const int32_t x : m.tokens) put_i32(payload, x);
        o.obj.push_back(std::pair<std::string, Json>{"bin", jmk_i((int64_t) payload.size())});
    }
    return finish_frame(Geni::msg_kind, dump(o), payload);
}
Geni decode_geni_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Geni::msg_kind) throw wire_error("decode_geni: kind " + std::to_string(h.kind) + " is not geni's");
    Geni m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_geni: the header is not an object");
    {
        const Json* p = jget(o, "max_new");
        if (p == nullptr) throw wire_error("geni: missing field 'max_new'");
        const Json& v = *p;
        m.max_new = jnum(v, "max_new");
    }
    {
        const Json* p = jget(o, "rank");
        if (p != nullptr) {
            const Json& v = *p;
            m.rank = jnum(v, "rank");
        }
    }
    {
        const Json* p = jget(o, "file");
        if (p == nullptr) throw wire_error("geni: missing field 'file'");
        const Json& v = *p;
        m.file = jstr(v, "file");
    }
    {
        const Json* p = jget(o, "sampling");
        if (p != nullptr) {
            const Json& v = *p;
            m.sampling = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("geni.sampling: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
        }
    }
    {
        const Json* p = jget(o, "conv");
        if (p != nullptr) {
            const Json& v = *p;
            m.conv = jnum(v, "conv");
        }
    }
    {
        const Json* p = jget(o, "gt");
        if (p != nullptr) {
            const Json& v = *p;
            m.gt = jnum(v, "gt");
        }
    }
    {
        const Json* bin = jget(o, "bin");
        if (bin != nullptr && jnum(*bin, "bin") != (int64_t) h.payload.size())
            throw wire_error("geni.bin: the header's bin does not match the payload");
        m.tokens.resize(h.payload.size() / 4);
        for (size_t k = 0; k < m.tokens.size(); ++k) {
            int32_t v;
            std::memcpy(&v, h.payload.data() + k * 4, 4);
            m.tokens[k] = v;
        }
    }
    return m;
}
// ---- bgen (kind 22, server->engine) ----
std::vector<uint8_t> encode_bgen_impl(const Bgen& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
    if (m.slot) {
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) *m.slot)});
    }
        o.obj.push_back(std::pair<std::string, Json>{"max_new", jmk_i((int64_t) m.max_new)});
    if (m.rank) {
        o.obj.push_back(std::pair<std::string, Json>{"rank", jmk_i((int64_t) *m.rank)});
    }
    if (m.sampling) {
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : *m.sampling) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"sampling", ko});
        }
    }
    if (m.conv) {
        o.obj.push_back(std::pair<std::string, Json>{"conv", jmk_i((int64_t) *m.conv)});
    }
    if (m.gt) {
        o.obj.push_back(std::pair<std::string, Json>{"gt", jmk_i((int64_t) *m.gt)});
    }
    {
        for (const int32_t x : m.tokens) put_i32(payload, x);
        o.obj.push_back(std::pair<std::string, Json>{"bin", jmk_i((int64_t) payload.size())});
    }
    return finish_frame(Bgen::msg_kind, dump(o), payload);
}
Bgen decode_bgen_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bgen::msg_kind) throw wire_error("decode_bgen: kind " + std::to_string(h.kind) + " is not bgen's");
    Bgen m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bgen: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p != nullptr) {
            const Json& v = *p;
            m.slot = jnum(v, "slot");
        }
    }
    {
        const Json* p = jget(o, "max_new");
        if (p == nullptr) throw wire_error("bgen: missing field 'max_new'");
        const Json& v = *p;
        m.max_new = jnum(v, "max_new");
    }
    {
        const Json* p = jget(o, "rank");
        if (p != nullptr) {
            const Json& v = *p;
            m.rank = jnum(v, "rank");
        }
    }
    {
        const Json* p = jget(o, "sampling");
        if (p != nullptr) {
            const Json& v = *p;
            m.sampling = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("bgen.sampling: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
        }
    }
    {
        const Json* p = jget(o, "conv");
        if (p != nullptr) {
            const Json& v = *p;
            m.conv = jnum(v, "conv");
        }
    }
    {
        const Json* p = jget(o, "gt");
        if (p != nullptr) {
            const Json& v = *p;
            m.gt = jnum(v, "gt");
        }
    }
    {
        const Json* bin = jget(o, "bin");
        if (bin != nullptr && jnum(*bin, "bin") != (int64_t) h.payload.size())
            throw wire_error("bgen.bin: the header's bin does not match the payload");
        m.tokens.resize(h.payload.size() / 4);
        for (size_t k = 0; k < m.tokens.size(); ++k) {
            int32_t v;
            std::memcpy(&v, h.payload.data() + k * 4, 4);
            m.tokens[k] = v;
        }
    }
    return m;
}
// ---- bgeni (kind 23, server->engine) ----
std::vector<uint8_t> encode_bgeni_impl(const Bgeni& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
    if (m.slot) {
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) *m.slot)});
    }
        o.obj.push_back(std::pair<std::string, Json>{"max_new", jmk_i((int64_t) m.max_new)});
    if (m.rank) {
        o.obj.push_back(std::pair<std::string, Json>{"rank", jmk_i((int64_t) *m.rank)});
    }
        o.obj.push_back(std::pair<std::string, Json>{"file", jmk_s(m.file)});
    if (m.sampling) {
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : *m.sampling) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"sampling", ko});
        }
    }
    if (m.conv) {
        o.obj.push_back(std::pair<std::string, Json>{"conv", jmk_i((int64_t) *m.conv)});
    }
    if (m.gt) {
        o.obj.push_back(std::pair<std::string, Json>{"gt", jmk_i((int64_t) *m.gt)});
    }
    {
        for (const int32_t x : m.tokens) put_i32(payload, x);
        o.obj.push_back(std::pair<std::string, Json>{"bin", jmk_i((int64_t) payload.size())});
    }
    return finish_frame(Bgeni::msg_kind, dump(o), payload);
}
Bgeni decode_bgeni_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bgeni::msg_kind) throw wire_error("decode_bgeni: kind " + std::to_string(h.kind) + " is not bgeni's");
    Bgeni m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bgeni: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p != nullptr) {
            const Json& v = *p;
            m.slot = jnum(v, "slot");
        }
    }
    {
        const Json* p = jget(o, "max_new");
        if (p == nullptr) throw wire_error("bgeni: missing field 'max_new'");
        const Json& v = *p;
        m.max_new = jnum(v, "max_new");
    }
    {
        const Json* p = jget(o, "rank");
        if (p != nullptr) {
            const Json& v = *p;
            m.rank = jnum(v, "rank");
        }
    }
    {
        const Json* p = jget(o, "file");
        if (p == nullptr) throw wire_error("bgeni: missing field 'file'");
        const Json& v = *p;
        m.file = jstr(v, "file");
    }
    {
        const Json* p = jget(o, "sampling");
        if (p != nullptr) {
            const Json& v = *p;
            m.sampling = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("bgeni.sampling: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
        }
    }
    {
        const Json* p = jget(o, "conv");
        if (p != nullptr) {
            const Json& v = *p;
            m.conv = jnum(v, "conv");
        }
    }
    {
        const Json* p = jget(o, "gt");
        if (p != nullptr) {
            const Json& v = *p;
            m.gt = jnum(v, "gt");
        }
    }
    {
        const Json* bin = jget(o, "bin");
        if (bin != nullptr && jnum(*bin, "bin") != (int64_t) h.payload.size())
            throw wire_error("bgeni.bin: the header's bin does not match the payload");
        m.tokens.resize(h.payload.size() / 4);
        for (size_t k = 0; k < m.tokens.size(); ++k) {
            int32_t v;
            std::memcpy(&v, h.payload.data() + k * 4, 4);
            m.tokens[k] = v;
        }
    }
    return m;
}
// ---- stop (kind 24, server->engine) ----
std::vector<uint8_t> encode_stop_impl(const Stop&) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
    return finish_frame(Stop::msg_kind, dump(o), payload);
}
Stop decode_stop_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Stop::msg_kind) throw wire_error("decode_stop: kind " + std::to_string(h.kind) + " is not stop's");
    Stop m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_stop: the header is not an object");
    return m;
}
// ---- bstop (kind 25, server->engine) ----
std::vector<uint8_t> encode_bstop_impl(const Bstop& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
    return finish_frame(Bstop::msg_kind, dump(o), payload);
}
Bstop decode_bstop_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bstop::msg_kind) throw wire_error("decode_bstop: kind " + std::to_string(h.kind) + " is not bstop's");
    Bstop m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bstop: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bstop: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    return m;
}
// ---- byield (kind 26, server->engine) ----
std::vector<uint8_t> encode_byield_impl(const Byield& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
    return finish_frame(Byield::msg_kind, dump(o), payload);
}
Byield decode_byield_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Byield::msg_kind) throw wire_error("decode_byield: kind " + std::to_string(h.kind) + " is not byield's");
    Byield m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_byield: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("byield: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    return m;
}
// ---- vram_target (kind 27, server->engine) ----
std::vector<uint8_t> encode_vram_target_impl(const VramTarget& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
    if (m.reserve_mib) {
        o.obj.push_back(std::pair<std::string, Json>{"reserve_mib", jmk_i((int64_t) *m.reserve_mib)});
    }
    return finish_frame(VramTarget::msg_kind, dump(o), payload);
}
VramTarget decode_vram_target_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != VramTarget::msg_kind) throw wire_error("decode_vram_target: kind " + std::to_string(h.kind) + " is not vram_target's");
    VramTarget m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_vram_target: the header is not an object");
    {
        const Json* p = jget(o, "reserve_mib");
        if (p != nullptr) {
            const Json& v = *p;
            m.reserve_mib = jnum(v, "reserve_mib");
        }
    }
    return m;
}
// ---- vlend (kind 28, server->engine) ----
std::vector<uint8_t> encode_vlend_impl(const Vlend& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"mib", jmk_i((int64_t) m.mib)});
    return finish_frame(Vlend::msg_kind, dump(o), payload);
}
Vlend decode_vlend_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Vlend::msg_kind) throw wire_error("decode_vlend: kind " + std::to_string(h.kind) + " is not vlend's");
    Vlend m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_vlend: the header is not an object");
    {
        const Json* p = jget(o, "mib");
        if (p == nullptr) throw wire_error("vlend: missing field 'mib'");
        const Json& v = *p;
        m.mib = jnum(v, "mib");
    }
    return m;
}
// ---- vreclaim (kind 29, server->engine) ----
std::vector<uint8_t> encode_vreclaim_impl(const Vreclaim&) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
    return finish_frame(Vreclaim::msg_kind, dump(o), payload);
}
Vreclaim decode_vreclaim_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Vreclaim::msg_kind) throw wire_error("decode_vreclaim: kind " + std::to_string(h.kind) + " is not vreclaim's");
    Vreclaim m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_vreclaim: the header is not an object");
    return m;
}
// ---- quit (kind 30, server->engine) ----
std::vector<uint8_t> encode_quit_impl(const Quit&) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
    return finish_frame(Quit::msg_kind, dump(o), payload);
}
Quit decode_quit_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Quit::msg_kind) throw wire_error("decode_quit: kind " + std::to_string(h.kind) + " is not quit's");
    Quit m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_quit: the header is not an object");
    return m;
}
// ---- conv_out (kind 31, server->engine) ----
std::vector<uint8_t> encode_conv_out_impl(const ConvOut& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"id", jmk_i((int64_t) m.id)});
    {
        for (const int32_t x : m.tokens) put_i32(payload, x);
        o.obj.push_back(std::pair<std::string, Json>{"bin", jmk_i((int64_t) payload.size())});
    }
    return finish_frame(ConvOut::msg_kind, dump(o), payload);
}
ConvOut decode_conv_out_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != ConvOut::msg_kind) throw wire_error("decode_conv_out: kind " + std::to_string(h.kind) + " is not conv_out's");
    ConvOut m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_conv_out: the header is not an object");
    {
        const Json* p = jget(o, "id");
        if (p == nullptr) throw wire_error("conv_out: missing field 'id'");
        const Json& v = *p;
        m.id = jnum(v, "id");
    }
    {
        const Json* bin = jget(o, "bin");
        if (bin != nullptr && jnum(*bin, "bin") != (int64_t) h.payload.size())
            throw wire_error("conv_out.bin: the header's bin does not match the payload");
        m.tokens.resize(h.payload.size() / 4);
        for (size_t k = 0; k < m.tokens.size(); ++k) {
            int32_t v;
            std::memcpy(&v, h.payload.data() + k * 4, 4);
            m.tokens[k] = v;
        }
    }
    return m;
}
// ---- conv_in (kind 32, server->engine) ----
std::vector<uint8_t> encode_conv_in_impl(const ConvIn& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"file", jmk_s(m.file)});
    return finish_frame(ConvIn::msg_kind, dump(o), payload);
}
ConvIn decode_conv_in_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != ConvIn::msg_kind) throw wire_error("decode_conv_in: kind " + std::to_string(h.kind) + " is not conv_in's");
    ConvIn m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_conv_in: the header is not an object");
    {
        const Json* p = jget(o, "file");
        if (p == nullptr) throw wire_error("conv_in: missing field 'file'");
        const Json& v = *p;
        m.file = jstr(v, "file");
    }
    return m;
}
// ---- ready (kind 40, engine->server) ----
std::vector<uint8_t> encode_ready_impl(const Ready& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"max_context", jmk_i((int64_t) m.max_context)});
        o.obj.push_back(std::pair<std::string, Json>{"stop", jmk_b(m.stop)});
    return finish_frame(Ready::msg_kind, dump(o), payload);
}
Ready decode_ready_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Ready::msg_kind) throw wire_error("decode_ready: kind " + std::to_string(h.kind) + " is not ready's");
    Ready m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_ready: the header is not an object");
    {
        const Json* p = jget(o, "max_context");
        if (p == nullptr) throw wire_error("ready: missing field 'max_context'");
        const Json& v = *p;
        m.max_context = jnum(v, "max_context");
    }
    {
        const Json* p = jget(o, "stop");
        if (p == nullptr) throw wire_error("ready: missing field 'stop'");
        const Json& v = *p;
        m.stop = jbool(v, "stop");
    }
    return m;
}
// ---- info (kind 41, engine->server) ----
std::vector<uint8_t> encode_info_impl(const Info& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : m.entries) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"entries", ko});
        }
    return finish_frame(Info::msg_kind, dump(o), payload);
}
Info decode_info_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Info::msg_kind) throw wire_error("decode_info: kind " + std::to_string(h.kind) + " is not info's");
    Info m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_info: the header is not an object");
    {
        const Json* p = jget(o, "entries");
        if (p == nullptr) throw wire_error("info: missing field 'entries'");
        const Json& v = *p;
        m.entries = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("info.entries: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
    }
    return m;
}
// ---- pp (kind 42, engine->server) ----
std::vector<uint8_t> encode_pp_impl(const Pp& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"done", jmk_i((int64_t) m.done)});
        o.obj.push_back(std::pair<std::string, Json>{"total", jmk_i((int64_t) m.total)});
        o.obj.push_back(std::pair<std::string, Json>{"ms", jmk_d(m.ms)});
    if (m.rate) {
        o.obj.push_back(std::pair<std::string, Json>{"rate", jmk_d(*m.rate)});
    }
        o.obj.push_back(std::pair<std::string, Json>{"new_read", jmk_i((int64_t) m.new_read)});
        o.obj.push_back(std::pair<std::string, Json>{"read_ms", jmk_d(m.read_ms)});
        o.obj.push_back(std::pair<std::string, Json>{"rid", jmk_i((int64_t) m.rid)});
    if (m.stage_ms) {
        o.obj.push_back(std::pair<std::string, Json>{"stage_ms", jmk_d(*m.stage_ms)});
    }
    return finish_frame(Pp::msg_kind, dump(o), payload);
}
Pp decode_pp_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Pp::msg_kind) throw wire_error("decode_pp: kind " + std::to_string(h.kind) + " is not pp's");
    Pp m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_pp: the header is not an object");
    {
        const Json* p = jget(o, "done");
        if (p == nullptr) throw wire_error("pp: missing field 'done'");
        const Json& v = *p;
        m.done = jnum(v, "done");
    }
    {
        const Json* p = jget(o, "total");
        if (p == nullptr) throw wire_error("pp: missing field 'total'");
        const Json& v = *p;
        m.total = jnum(v, "total");
    }
    {
        const Json* p = jget(o, "ms");
        if (p == nullptr) throw wire_error("pp: missing field 'ms'");
        const Json& v = *p;
        m.ms = jreal(v, "ms");
    }
    {
        const Json* p = jget(o, "rate");
        if (p != nullptr) {
            const Json& v = *p;
            m.rate = jreal(v, "rate");
        }
    }
    {
        const Json* p = jget(o, "new_read");
        if (p == nullptr) throw wire_error("pp: missing field 'new_read'");
        const Json& v = *p;
        m.new_read = jnum(v, "new_read");
    }
    {
        const Json* p = jget(o, "read_ms");
        if (p == nullptr) throw wire_error("pp: missing field 'read_ms'");
        const Json& v = *p;
        m.read_ms = jreal(v, "read_ms");
    }
    {
        const Json* p = jget(o, "rid");
        if (p == nullptr) throw wire_error("pp: missing field 'rid'");
        const Json& v = *p;
        m.rid = jnum(v, "rid");
    }
    {
        const Json* p = jget(o, "stage_ms");
        if (p != nullptr) {
            const Json& v = *p;
            m.stage_ms = jreal(v, "stage_ms");
        }
    }
    return m;
}
// ---- resume (kind 43, engine->server) ----
std::vector<uint8_t> encode_resume_impl(const Resume& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"reused", jmk_i((int64_t) m.reused)});
    return finish_frame(Resume::msg_kind, dump(o), payload);
}
Resume decode_resume_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Resume::msg_kind) throw wire_error("decode_resume: kind " + std::to_string(h.kind) + " is not resume's");
    Resume m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_resume: the header is not an object");
    {
        const Json* p = jget(o, "reused");
        if (p == nullptr) throw wire_error("resume: missing field 'reused'");
        const Json& v = *p;
        m.reused = jnum(v, "reused");
    }
    return m;
}
// ---- reused (kind 44, engine->server) ----
std::vector<uint8_t> encode_reused_impl(const Reused& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"tokens_read", jmk_i((int64_t) m.tokens_read)});
    return finish_frame(Reused::msg_kind, dump(o), payload);
}
Reused decode_reused_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Reused::msg_kind) throw wire_error("decode_reused: kind " + std::to_string(h.kind) + " is not reused's");
    Reused m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_reused: the header is not an object");
    {
        const Json* p = jget(o, "tokens_read");
        if (p == nullptr) throw wire_error("reused: missing field 'tokens_read'");
        const Json& v = *p;
        m.tokens_read = jnum(v, "tokens_read");
    }
    return m;
}
// ---- rhb (kind 45, engine->server) ----
std::vector<uint8_t> encode_rhb_impl(const Rhb& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"rid", jmk_i((int64_t) m.rid)});
        o.obj.push_back(std::pair<std::string, Json>{"stage", jmk_s(m.stage)});
        o.obj.push_back(std::pair<std::string, Json>{"done", jmk_i((int64_t) m.done)});
        o.obj.push_back(std::pair<std::string, Json>{"new", jmk_i((int64_t) m.new_)});
        o.obj.push_back(std::pair<std::string, Json>{"reused", jmk_i((int64_t) m.reused)});
        o.obj.push_back(std::pair<std::string, Json>{"pass_i", jmk_i((int64_t) m.pass_i)});
        o.obj.push_back(std::pair<std::string, Json>{"pass_n", jmk_i((int64_t) m.pass_n)});
        o.obj.push_back(std::pair<std::string, Json>{"ms", jmk_d(m.ms)});
    if (m.stage_ms) {
        o.obj.push_back(std::pair<std::string, Json>{"stage_ms", jmk_d(*m.stage_ms)});
    }
    if (m.pos0) {
        o.obj.push_back(std::pair<std::string, Json>{"pos0", jmk_i((int64_t) *m.pos0)});
    }
    if (m.chunk) {
        o.obj.push_back(std::pair<std::string, Json>{"chunk", jmk_i((int64_t) *m.chunk)});
    }
    if (m.slot) {
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) *m.slot)});
    }
    return finish_frame(Rhb::msg_kind, dump(o), payload);
}
Rhb decode_rhb_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Rhb::msg_kind) throw wire_error("decode_rhb: kind " + std::to_string(h.kind) + " is not rhb's");
    Rhb m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_rhb: the header is not an object");
    {
        const Json* p = jget(o, "rid");
        if (p == nullptr) throw wire_error("rhb: missing field 'rid'");
        const Json& v = *p;
        m.rid = jnum(v, "rid");
    }
    {
        const Json* p = jget(o, "stage");
        if (p == nullptr) throw wire_error("rhb: missing field 'stage'");
        const Json& v = *p;
        m.stage = jstr(v, "stage");
    }
    {
        const Json* p = jget(o, "done");
        if (p == nullptr) throw wire_error("rhb: missing field 'done'");
        const Json& v = *p;
        m.done = jnum(v, "done");
    }
    {
        const Json* p = jget(o, "new");
        if (p == nullptr) throw wire_error("rhb: missing field 'new'");
        const Json& v = *p;
        m.new_ = jnum(v, "new");
    }
    {
        const Json* p = jget(o, "reused");
        if (p == nullptr) throw wire_error("rhb: missing field 'reused'");
        const Json& v = *p;
        m.reused = jnum(v, "reused");
    }
    {
        const Json* p = jget(o, "pass_i");
        if (p == nullptr) throw wire_error("rhb: missing field 'pass_i'");
        const Json& v = *p;
        m.pass_i = jnum(v, "pass_i");
    }
    {
        const Json* p = jget(o, "pass_n");
        if (p == nullptr) throw wire_error("rhb: missing field 'pass_n'");
        const Json& v = *p;
        m.pass_n = jnum(v, "pass_n");
    }
    {
        const Json* p = jget(o, "ms");
        if (p == nullptr) throw wire_error("rhb: missing field 'ms'");
        const Json& v = *p;
        m.ms = jreal(v, "ms");
    }
    {
        const Json* p = jget(o, "stage_ms");
        if (p != nullptr) {
            const Json& v = *p;
            m.stage_ms = jreal(v, "stage_ms");
        }
    }
    {
        const Json* p = jget(o, "pos0");
        if (p != nullptr) {
            const Json& v = *p;
            m.pos0 = jnum(v, "pos0");
        }
    }
    {
        const Json* p = jget(o, "chunk");
        if (p != nullptr) {
            const Json& v = *p;
            m.chunk = jnum(v, "chunk");
        }
    }
    {
        const Json* p = jget(o, "slot");
        if (p != nullptr) {
            const Json& v = *p;
            m.slot = jnum(v, "slot");
        }
    }
    return m;
}
// ---- rdone (kind 46, engine->server) ----
std::vector<uint8_t> encode_rdone_impl(const Rdone& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"rid", jmk_i((int64_t) m.rid)});
        o.obj.push_back(std::pair<std::string, Json>{"new", jmk_i((int64_t) m.new_)});
        o.obj.push_back(std::pair<std::string, Json>{"ms", jmk_d(m.ms)});
    if (m.stage_ms) {
        o.obj.push_back(std::pair<std::string, Json>{"stage_ms", jmk_d(*m.stage_ms)});
    }
    return finish_frame(Rdone::msg_kind, dump(o), payload);
}
Rdone decode_rdone_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Rdone::msg_kind) throw wire_error("decode_rdone: kind " + std::to_string(h.kind) + " is not rdone's");
    Rdone m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_rdone: the header is not an object");
    {
        const Json* p = jget(o, "rid");
        if (p == nullptr) throw wire_error("rdone: missing field 'rid'");
        const Json& v = *p;
        m.rid = jnum(v, "rid");
    }
    {
        const Json* p = jget(o, "new");
        if (p == nullptr) throw wire_error("rdone: missing field 'new'");
        const Json& v = *p;
        m.new_ = jnum(v, "new");
    }
    {
        const Json* p = jget(o, "ms");
        if (p == nullptr) throw wire_error("rdone: missing field 'ms'");
        const Json& v = *p;
        m.ms = jreal(v, "ms");
    }
    {
        const Json* p = jget(o, "stage_ms");
        if (p != nullptr) {
            const Json& v = *p;
            m.stage_ms = jreal(v, "stage_ms");
        }
    }
    return m;
}
// ---- done (kind 47, engine->server) ----
std::vector<uint8_t> encode_done_impl(const Done& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"produced", jmk_i((int64_t) m.produced)});
        o.obj.push_back(std::pair<std::string, Json>{"prompt", jmk_i((int64_t) m.prompt)});
        o.obj.push_back(std::pair<std::string, Json>{"prompt_ms", jmk_d(m.prompt_ms)});
        o.obj.push_back(std::pair<std::string, Json>{"decode_ms", jmk_d(m.decode_ms)});
        o.obj.push_back(std::pair<std::string, Json>{"finish", jmk_s(m.finish)});
        o.obj.push_back(std::pair<std::string, Json>{"draft_accepted", jmk_i((int64_t) m.draft_accepted)});
        o.obj.push_back(std::pair<std::string, Json>{"draft_offered", jmk_i((int64_t) m.draft_offered)});
        o.obj.push_back(std::pair<std::string, Json>{"resume", jmk_i((int64_t) m.resume)});
        o.obj.push_back(std::pair<std::string, Json>{"hits", jmk_i((int64_t) m.hits)});
        o.obj.push_back(std::pair<std::string, Json>{"lookups", jmk_i((int64_t) m.lookups)});
        o.obj.push_back(std::pair<std::string, Json>{"ram_reads", jmk_i((int64_t) m.ram_reads)});
        o.obj.push_back(std::pair<std::string, Json>{"file_reads", jmk_i((int64_t) m.file_reads)});
        o.obj.push_back(std::pair<std::string, Json>{"file_mb", jmk_d(m.file_mb)});
        o.obj.push_back(std::pair<std::string, Json>{"read_tokens", jmk_i((int64_t) m.read_tokens)});
        o.obj.push_back(std::pair<std::string, Json>{"offload", jmk_i((int64_t) m.offload)});
        o.obj.push_back(std::pair<std::string, Json>{"chain", jmk_s(m.chain)});
    if (m.chunk) {
        o.obj.push_back(std::pair<std::string, Json>{"chunk", jmk_i((int64_t) *m.chunk)});
    }
    if (m.experts_streamed) {
        o.obj.push_back(std::pair<std::string, Json>{"experts_streamed", jmk_i((int64_t) *m.experts_streamed)});
    }
    if (m.paused_layer) {
        o.obj.push_back(std::pair<std::string, Json>{"paused_layer", jmk_i((int64_t) *m.paused_layer)});
    }
    if (m.paused_chunk) {
        o.obj.push_back(std::pair<std::string, Json>{"paused_chunk", jmk_i((int64_t) *m.paused_chunk)});
    }
    if (m.paused_at) {
        o.obj.push_back(std::pair<std::string, Json>{"paused_at", jmk_i((int64_t) *m.paused_at)});
    }
    return finish_frame(Done::msg_kind, dump(o), payload);
}
Done decode_done_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Done::msg_kind) throw wire_error("decode_done: kind " + std::to_string(h.kind) + " is not done's");
    Done m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_done: the header is not an object");
    {
        const Json* p = jget(o, "produced");
        if (p == nullptr) throw wire_error("done: missing field 'produced'");
        const Json& v = *p;
        m.produced = jnum(v, "produced");
    }
    {
        const Json* p = jget(o, "prompt");
        if (p == nullptr) throw wire_error("done: missing field 'prompt'");
        const Json& v = *p;
        m.prompt = jnum(v, "prompt");
    }
    {
        const Json* p = jget(o, "prompt_ms");
        if (p == nullptr) throw wire_error("done: missing field 'prompt_ms'");
        const Json& v = *p;
        m.prompt_ms = jreal(v, "prompt_ms");
    }
    {
        const Json* p = jget(o, "decode_ms");
        if (p == nullptr) throw wire_error("done: missing field 'decode_ms'");
        const Json& v = *p;
        m.decode_ms = jreal(v, "decode_ms");
    }
    {
        const Json* p = jget(o, "finish");
        if (p == nullptr) throw wire_error("done: missing field 'finish'");
        const Json& v = *p;
        m.finish = jstr(v, "finish");
    }
    {
        const Json* p = jget(o, "draft_accepted");
        if (p == nullptr) throw wire_error("done: missing field 'draft_accepted'");
        const Json& v = *p;
        m.draft_accepted = jnum(v, "draft_accepted");
    }
    {
        const Json* p = jget(o, "draft_offered");
        if (p == nullptr) throw wire_error("done: missing field 'draft_offered'");
        const Json& v = *p;
        m.draft_offered = jnum(v, "draft_offered");
    }
    {
        const Json* p = jget(o, "resume");
        if (p == nullptr) throw wire_error("done: missing field 'resume'");
        const Json& v = *p;
        m.resume = jnum(v, "resume");
    }
    {
        const Json* p = jget(o, "hits");
        if (p == nullptr) throw wire_error("done: missing field 'hits'");
        const Json& v = *p;
        m.hits = jnum(v, "hits");
    }
    {
        const Json* p = jget(o, "lookups");
        if (p == nullptr) throw wire_error("done: missing field 'lookups'");
        const Json& v = *p;
        m.lookups = jnum(v, "lookups");
    }
    {
        const Json* p = jget(o, "ram_reads");
        if (p == nullptr) throw wire_error("done: missing field 'ram_reads'");
        const Json& v = *p;
        m.ram_reads = jnum(v, "ram_reads");
    }
    {
        const Json* p = jget(o, "file_reads");
        if (p == nullptr) throw wire_error("done: missing field 'file_reads'");
        const Json& v = *p;
        m.file_reads = jnum(v, "file_reads");
    }
    {
        const Json* p = jget(o, "file_mb");
        if (p == nullptr) throw wire_error("done: missing field 'file_mb'");
        const Json& v = *p;
        m.file_mb = jreal(v, "file_mb");
    }
    {
        const Json* p = jget(o, "read_tokens");
        if (p == nullptr) throw wire_error("done: missing field 'read_tokens'");
        const Json& v = *p;
        m.read_tokens = jnum(v, "read_tokens");
    }
    {
        const Json* p = jget(o, "offload");
        if (p == nullptr) throw wire_error("done: missing field 'offload'");
        const Json& v = *p;
        m.offload = jnum(v, "offload");
    }
    {
        const Json* p = jget(o, "chain");
        if (p == nullptr) throw wire_error("done: missing field 'chain'");
        const Json& v = *p;
        m.chain = jstr(v, "chain");
    }
    {
        const Json* p = jget(o, "chunk");
        if (p != nullptr) {
            const Json& v = *p;
            m.chunk = jnum(v, "chunk");
        }
    }
    {
        const Json* p = jget(o, "experts_streamed");
        if (p != nullptr) {
            const Json& v = *p;
            m.experts_streamed = jnum(v, "experts_streamed");
        }
    }
    {
        const Json* p = jget(o, "paused_layer");
        if (p != nullptr) {
            const Json& v = *p;
            m.paused_layer = jnum(v, "paused_layer");
        }
    }
    {
        const Json* p = jget(o, "paused_chunk");
        if (p != nullptr) {
            const Json& v = *p;
            m.paused_chunk = jnum(v, "paused_chunk");
        }
    }
    {
        const Json* p = jget(o, "paused_at");
        if (p != nullptr) {
            const Json& v = *p;
            m.paused_at = jnum(v, "paused_at");
        }
    }
    return m;
}
// ---- bdone (kind 48, engine->server) ----
std::vector<uint8_t> encode_bdone_impl(const Bdone& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"produced", jmk_i((int64_t) m.produced)});
        o.obj.push_back(std::pair<std::string, Json>{"finish", jmk_s(m.finish)});
        o.obj.push_back(std::pair<std::string, Json>{"ms", jmk_d(m.ms)});
    if (m.hits) {
        o.obj.push_back(std::pair<std::string, Json>{"hits", jmk_i((int64_t) *m.hits)});
    }
    if (m.lookups) {
        o.obj.push_back(std::pair<std::string, Json>{"lookups", jmk_i((int64_t) *m.lookups)});
    }
    if (m.drafts_accepted) {
        o.obj.push_back(std::pair<std::string, Json>{"drafts_accepted", jmk_i((int64_t) *m.drafts_accepted)});
    }
    if (m.drafts_offered) {
        o.obj.push_back(std::pair<std::string, Json>{"drafts_offered", jmk_i((int64_t) *m.drafts_offered)});
    }
    return finish_frame(Bdone::msg_kind, dump(o), payload);
}
Bdone decode_bdone_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bdone::msg_kind) throw wire_error("decode_bdone: kind " + std::to_string(h.kind) + " is not bdone's");
    Bdone m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bdone: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bdone: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "produced");
        if (p == nullptr) throw wire_error("bdone: missing field 'produced'");
        const Json& v = *p;
        m.produced = jnum(v, "produced");
    }
    {
        const Json* p = jget(o, "finish");
        if (p == nullptr) throw wire_error("bdone: missing field 'finish'");
        const Json& v = *p;
        m.finish = jstr(v, "finish");
    }
    {
        const Json* p = jget(o, "ms");
        if (p == nullptr) throw wire_error("bdone: missing field 'ms'");
        const Json& v = *p;
        m.ms = jreal(v, "ms");
    }
    {
        const Json* p = jget(o, "hits");
        if (p != nullptr) {
            const Json& v = *p;
            m.hits = jnum(v, "hits");
        }
    }
    {
        const Json* p = jget(o, "lookups");
        if (p != nullptr) {
            const Json& v = *p;
            m.lookups = jnum(v, "lookups");
        }
    }
    {
        const Json* p = jget(o, "drafts_accepted");
        if (p != nullptr) {
            const Json& v = *p;
            m.drafts_accepted = jnum(v, "drafts_accepted");
        }
    }
    {
        const Json* p = jget(o, "drafts_offered");
        if (p != nullptr) {
            const Json& v = *p;
            m.drafts_offered = jnum(v, "drafts_offered");
        }
    }
    return m;
}
// ---- badm (kind 49, engine->server) ----
std::vector<uint8_t> encode_badm_impl(const Badm& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"ok", jmk_b(m.ok)});
    if (m.reason) {
        o.obj.push_back(std::pair<std::string, Json>{"reason", jmk_s(*m.reason)});
    }
    return finish_frame(Badm::msg_kind, dump(o), payload);
}
Badm decode_badm_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Badm::msg_kind) throw wire_error("decode_badm: kind " + std::to_string(h.kind) + " is not badm's");
    Badm m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_badm: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("badm: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "ok");
        if (p == nullptr) throw wire_error("badm: missing field 'ok'");
        const Json& v = *p;
        m.ok = jbool(v, "ok");
    }
    {
        const Json* p = jget(o, "reason");
        if (p != nullptr) {
            const Json& v = *p;
            m.reason = jstr(v, "reason");
        }
    }
    return m;
}
// ---- bq (kind 50, engine->server) ----
std::vector<uint8_t> encode_bq_impl(const Bq& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"admit", jmk_b(m.admit)});
    return finish_frame(Bq::msg_kind, dump(o), payload);
}
Bq decode_bq_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bq::msg_kind) throw wire_error("decode_bq: kind " + std::to_string(h.kind) + " is not bq's");
    Bq m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bq: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bq: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "admit");
        if (p == nullptr) throw wire_error("bq: missing field 'admit'");
        const Json& v = *p;
        m.admit = jbool(v, "admit");
    }
    return m;
}
// ---- brp (kind 51, engine->server) ----
std::vector<uint8_t> encode_brp_impl(const Brp& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"pos", jmk_i((int64_t) m.pos)});
        o.obj.push_back(std::pair<std::string, Json>{"total", jmk_i((int64_t) m.total)});
        o.obj.push_back(std::pair<std::string, Json>{"mib", jmk_d(m.mib)});
        o.obj.push_back(std::pair<std::string, Json>{"ms", jmk_d(m.ms)});
        o.obj.push_back(std::pair<std::string, Json>{"new_read", jmk_i((int64_t) m.new_read)});
        o.obj.push_back(std::pair<std::string, Json>{"read_ms", jmk_d(m.read_ms)});
    if (m.stage_ms) {
        o.obj.push_back(std::pair<std::string, Json>{"stage_ms", jmk_d(*m.stage_ms)});
    }
    return finish_frame(Brp::msg_kind, dump(o), payload);
}
Brp decode_brp_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Brp::msg_kind) throw wire_error("decode_brp: kind " + std::to_string(h.kind) + " is not brp's");
    Brp m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_brp: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("brp: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "pos");
        if (p == nullptr) throw wire_error("brp: missing field 'pos'");
        const Json& v = *p;
        m.pos = jnum(v, "pos");
    }
    {
        const Json* p = jget(o, "total");
        if (p == nullptr) throw wire_error("brp: missing field 'total'");
        const Json& v = *p;
        m.total = jnum(v, "total");
    }
    {
        const Json* p = jget(o, "mib");
        if (p == nullptr) throw wire_error("brp: missing field 'mib'");
        const Json& v = *p;
        m.mib = jreal(v, "mib");
    }
    {
        const Json* p = jget(o, "ms");
        if (p == nullptr) throw wire_error("brp: missing field 'ms'");
        const Json& v = *p;
        m.ms = jreal(v, "ms");
    }
    {
        const Json* p = jget(o, "new_read");
        if (p == nullptr) throw wire_error("brp: missing field 'new_read'");
        const Json& v = *p;
        m.new_read = jnum(v, "new_read");
    }
    {
        const Json* p = jget(o, "read_ms");
        if (p == nullptr) throw wire_error("brp: missing field 'read_ms'");
        const Json& v = *p;
        m.read_ms = jreal(v, "read_ms");
    }
    {
        const Json* p = jget(o, "stage_ms");
        if (p != nullptr) {
            const Json& v = *p;
            m.stage_ms = jreal(v, "stage_ms");
        }
    }
    return m;
}
// ---- bra (kind 52, engine->server) ----
std::vector<uint8_t> encode_bra_impl(const Bra& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"ok", jmk_b(m.ok)});
    if (m.prompt) {
        o.obj.push_back(std::pair<std::string, Json>{"prompt", jmk_i((int64_t) *m.prompt)});
    }
    if (m.reused) {
        o.obj.push_back(std::pair<std::string, Json>{"reused", jmk_i((int64_t) *m.reused)});
    }
    if (m.read_ms) {
        o.obj.push_back(std::pair<std::string, Json>{"read_ms", jmk_d(*m.read_ms)});
    }
    if (m.wait_ms) {
        o.obj.push_back(std::pair<std::string, Json>{"wait_ms", jmk_d(*m.wait_ms)});
    }
    if (m.stage_ms) {
        o.obj.push_back(std::pair<std::string, Json>{"stage_ms", jmk_d(*m.stage_ms)});
    }
    if (m.reason) {
        o.obj.push_back(std::pair<std::string, Json>{"reason", jmk_s(*m.reason)});
    }
    if (m.kept) {
        o.obj.push_back(std::pair<std::string, Json>{"kept", jmk_i((int64_t) *m.kept)});
    }
    return finish_frame(Bra::msg_kind, dump(o), payload);
}
Bra decode_bra_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bra::msg_kind) throw wire_error("decode_bra: kind " + std::to_string(h.kind) + " is not bra's");
    Bra m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bra: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bra: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "ok");
        if (p == nullptr) throw wire_error("bra: missing field 'ok'");
        const Json& v = *p;
        m.ok = jbool(v, "ok");
    }
    {
        const Json* p = jget(o, "prompt");
        if (p != nullptr) {
            const Json& v = *p;
            m.prompt = jnum(v, "prompt");
        }
    }
    {
        const Json* p = jget(o, "reused");
        if (p != nullptr) {
            const Json& v = *p;
            m.reused = jnum(v, "reused");
        }
    }
    {
        const Json* p = jget(o, "read_ms");
        if (p != nullptr) {
            const Json& v = *p;
            m.read_ms = jreal(v, "read_ms");
        }
    }
    {
        const Json* p = jget(o, "wait_ms");
        if (p != nullptr) {
            const Json& v = *p;
            m.wait_ms = jreal(v, "wait_ms");
        }
    }
    {
        const Json* p = jget(o, "stage_ms");
        if (p != nullptr) {
            const Json& v = *p;
            m.stage_ms = jreal(v, "stage_ms");
        }
    }
    {
        const Json* p = jget(o, "reason");
        if (p != nullptr) {
            const Json& v = *p;
            m.reason = jstr(v, "reason");
        }
    }
    {
        const Json* p = jget(o, "kept");
        if (p != nullptr) {
            const Json& v = *p;
            m.kept = jnum(v, "kept");
        }
    }
    return m;
}
// ---- bre (kind 53, engine->server) ----
std::vector<uint8_t> encode_bre_impl(const Bre& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"msg", jmk_s(m.msg)});
    return finish_frame(Bre::msg_kind, dump(o), payload);
}
Bre decode_bre_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bre::msg_kind) throw wire_error("decode_bre: kind " + std::to_string(h.kind) + " is not bre's");
    Bre m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bre: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bre: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "msg");
        if (p == nullptr) throw wire_error("bre: missing field 'msg'");
        const Json& v = *p;
        m.msg = jstr(v, "msg");
    }
    return m;
}
// ---- yielded (kind 54, engine->server) ----
std::vector<uint8_t> encode_yielded_impl(const Yielded& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"tokens_read", jmk_i((int64_t) m.tokens_read)});
    return finish_frame(Yielded::msg_kind, dump(o), payload);
}
Yielded decode_yielded_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Yielded::msg_kind) throw wire_error("decode_yielded: kind " + std::to_string(h.kind) + " is not yielded's");
    Yielded m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_yielded: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("yielded: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "tokens_read");
        if (p == nullptr) throw wire_error("yielded: missing field 'tokens_read'");
        const Json& v = *p;
        m.tokens_read = jnum(v, "tokens_read");
    }
    return m;
}
// ---- err (kind 55, engine->server) ----
std::vector<uint8_t> encode_err_impl(const Err& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"msg", jmk_s(m.msg)});
    return finish_frame(Err::msg_kind, dump(o), payload);
}
Err decode_err_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Err::msg_kind) throw wire_error("decode_err: kind " + std::to_string(h.kind) + " is not err's");
    Err m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_err: the header is not an object");
    {
        const Json* p = jget(o, "msg");
        if (p == nullptr) throw wire_error("err: missing field 'msg'");
        const Json& v = *p;
        m.msg = jstr(v, "msg");
    }
    return m;
}
// ---- fatal (kind 56, engine->server) ----
std::vector<uint8_t> encode_fatal_impl(const Fatal& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"msg", jmk_s(m.msg)});
    return finish_frame(Fatal::msg_kind, dump(o), payload);
}
Fatal decode_fatal_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Fatal::msg_kind) throw wire_error("decode_fatal: kind " + std::to_string(h.kind) + " is not fatal's");
    Fatal m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_fatal: the header is not an object");
    {
        const Json* p = jget(o, "msg");
        if (p == nullptr) throw wire_error("fatal: missing field 'msg'");
        const Json& v = *p;
        m.msg = jstr(v, "msg");
    }
    return m;
}
// ---- bstat (kind 57, engine->server) ----
std::vector<uint8_t> encode_bstat_impl(const Bstat& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"windows", jmk_i((int64_t) m.windows)});
        o.obj.push_back(std::pair<std::string, Json>{"processed_rows", jmk_i((int64_t) m.processed_rows)});
        o.obj.push_back(std::pair<std::string, Json>{"active_rows", jmk_i((int64_t) m.active_rows)});
        o.obj.push_back(std::pair<std::string, Json>{"elapsed_ms", jmk_i((int64_t) m.elapsed_ms)});
    return finish_frame(Bstat::msg_kind, dump(o), payload);
}
Bstat decode_bstat_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bstat::msg_kind) throw wire_error("decode_bstat: kind " + std::to_string(h.kind) + " is not bstat's");
    Bstat m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bstat: the header is not an object");
    {
        const Json* p = jget(o, "windows");
        if (p == nullptr) throw wire_error("bstat: missing field 'windows'");
        const Json& v = *p;
        m.windows = jnum(v, "windows");
    }
    {
        const Json* p = jget(o, "processed_rows");
        if (p == nullptr) throw wire_error("bstat: missing field 'processed_rows'");
        const Json& v = *p;
        m.processed_rows = jnum(v, "processed_rows");
    }
    {
        const Json* p = jget(o, "active_rows");
        if (p == nullptr) throw wire_error("bstat: missing field 'active_rows'");
        const Json& v = *p;
        m.active_rows = jnum(v, "active_rows");
    }
    {
        const Json* p = jget(o, "elapsed_ms");
        if (p == nullptr) throw wire_error("bstat: missing field 'elapsed_ms'");
        const Json& v = *p;
        m.elapsed_ms = jnum(v, "elapsed_ms");
    }
    return m;
}
// ---- pstat (kind 58, engine->server) ----
std::vector<uint8_t> encode_pstat_impl(const Pstat& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"stages", jmk_i((int64_t) m.stages)});
        o.obj.push_back(std::pair<std::string, Json>{"elapsed_us", jmk_i((int64_t) m.elapsed_us)});
        {
        std::vector<Json> a;
        for (const int64_t x : m.in_flight_us) a.push_back(jmk_i(x));
        o.obj.push_back(std::pair<std::string, Json>{"in_flight_us", jmk_arr(a)});
        }
    return finish_frame(Pstat::msg_kind, dump(o), payload);
}
Pstat decode_pstat_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Pstat::msg_kind) throw wire_error("decode_pstat: kind " + std::to_string(h.kind) + " is not pstat's");
    Pstat m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_pstat: the header is not an object");
    {
        const Json* p = jget(o, "stages");
        if (p == nullptr) throw wire_error("pstat: missing field 'stages'");
        const Json& v = *p;
        m.stages = jnum(v, "stages");
    }
    {
        const Json* p = jget(o, "elapsed_us");
        if (p == nullptr) throw wire_error("pstat: missing field 'elapsed_us'");
        const Json& v = *p;
        m.elapsed_us = jnum(v, "elapsed_us");
    }
    {
        const Json* p = jget(o, "in_flight_us");
        if (p == nullptr) throw wire_error("pstat: missing field 'in_flight_us'");
        const Json& v = *p;
        m.in_flight_us = [](const Json& v) { if (v.t != Json::T::Arr) throw wire_error("pstat.in_flight_us: not an array"); std::vector<int64_t> r; for (const Json& x : v.arr) r.push_back(jnum(x, "in_flight_us")); return r; }(v);
    }
    return m;
}
// ---- stat (kind 59, engine->server) ----
std::vector<uint8_t> encode_stat_impl(const Stat& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"tok_s", jmk_d(m.tok_s)});
        o.obj.push_back(std::pair<std::string, Json>{"ms_tok", jmk_d(m.ms_tok)});
    if (m.vram_hit) {
        o.obj.push_back(std::pair<std::string, Json>{"vram_hit", jmk_d(*m.vram_hit)});
    }
        o.obj.push_back(std::pair<std::string, Json>{"ram_fetch", jmk_d(m.ram_fetch)});
        o.obj.push_back(std::pair<std::string, Json>{"disk", jmk_d(m.disk)});
        o.obj.push_back(std::pair<std::string, Json>{"promo", jmk_d(m.promo)});
        o.obj.push_back(std::pair<std::string, Json>{"vram_used", jmk_i((int64_t) m.vram_used)});
        o.obj.push_back(std::pair<std::string, Json>{"vram_slots", jmk_i((int64_t) m.vram_slots)});
        o.obj.push_back(std::pair<std::string, Json>{"ram_used", jmk_i((int64_t) m.ram_used)});
        o.obj.push_back(std::pair<std::string, Json>{"ram_gb", jmk_d(m.ram_gb)});
        o.obj.push_back(std::pair<std::string, Json>{"vram_gb", jmk_d(m.vram_gb)});
        o.obj.push_back(std::pair<std::string, Json>{"disk_gb", jmk_d(m.disk_gb)});
        o.obj.push_back(std::pair<std::string, Json>{"draft_acc", jmk_i((int64_t) m.draft_acc)});
        o.obj.push_back(std::pair<std::string, Json>{"draft_off", jmk_i((int64_t) m.draft_off)});
        o.obj.push_back(std::pair<std::string, Json>{"active", jmk_i((int64_t) m.active)});
    return finish_frame(Stat::msg_kind, dump(o), payload);
}
Stat decode_stat_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Stat::msg_kind) throw wire_error("decode_stat: kind " + std::to_string(h.kind) + " is not stat's");
    Stat m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_stat: the header is not an object");
    {
        const Json* p = jget(o, "tok_s");
        if (p == nullptr) throw wire_error("stat: missing field 'tok_s'");
        const Json& v = *p;
        m.tok_s = jreal(v, "tok_s");
    }
    {
        const Json* p = jget(o, "ms_tok");
        if (p == nullptr) throw wire_error("stat: missing field 'ms_tok'");
        const Json& v = *p;
        m.ms_tok = jreal(v, "ms_tok");
    }
    {
        const Json* p = jget(o, "vram_hit");
        if (p != nullptr) {
            const Json& v = *p;
            m.vram_hit = jreal(v, "vram_hit");
        }
    }
    {
        const Json* p = jget(o, "ram_fetch");
        if (p == nullptr) throw wire_error("stat: missing field 'ram_fetch'");
        const Json& v = *p;
        m.ram_fetch = jreal(v, "ram_fetch");
    }
    {
        const Json* p = jget(o, "disk");
        if (p == nullptr) throw wire_error("stat: missing field 'disk'");
        const Json& v = *p;
        m.disk = jreal(v, "disk");
    }
    {
        const Json* p = jget(o, "promo");
        if (p == nullptr) throw wire_error("stat: missing field 'promo'");
        const Json& v = *p;
        m.promo = jreal(v, "promo");
    }
    {
        const Json* p = jget(o, "vram_used");
        if (p == nullptr) throw wire_error("stat: missing field 'vram_used'");
        const Json& v = *p;
        m.vram_used = jnum(v, "vram_used");
    }
    {
        const Json* p = jget(o, "vram_slots");
        if (p == nullptr) throw wire_error("stat: missing field 'vram_slots'");
        const Json& v = *p;
        m.vram_slots = jnum(v, "vram_slots");
    }
    {
        const Json* p = jget(o, "ram_used");
        if (p == nullptr) throw wire_error("stat: missing field 'ram_used'");
        const Json& v = *p;
        m.ram_used = jnum(v, "ram_used");
    }
    {
        const Json* p = jget(o, "ram_gb");
        if (p == nullptr) throw wire_error("stat: missing field 'ram_gb'");
        const Json& v = *p;
        m.ram_gb = jreal(v, "ram_gb");
    }
    {
        const Json* p = jget(o, "vram_gb");
        if (p == nullptr) throw wire_error("stat: missing field 'vram_gb'");
        const Json& v = *p;
        m.vram_gb = jreal(v, "vram_gb");
    }
    {
        const Json* p = jget(o, "disk_gb");
        if (p == nullptr) throw wire_error("stat: missing field 'disk_gb'");
        const Json& v = *p;
        m.disk_gb = jreal(v, "disk_gb");
    }
    {
        const Json* p = jget(o, "draft_acc");
        if (p == nullptr) throw wire_error("stat: missing field 'draft_acc'");
        const Json& v = *p;
        m.draft_acc = jnum(v, "draft_acc");
    }
    {
        const Json* p = jget(o, "draft_off");
        if (p == nullptr) throw wire_error("stat: missing field 'draft_off'");
        const Json& v = *p;
        m.draft_off = jnum(v, "draft_off");
    }
    {
        const Json* p = jget(o, "active");
        if (p == nullptr) throw wire_error("stat: missing field 'active'");
        const Json& v = *p;
        m.active = jnum(v, "active");
    }
    return m;
}
// ---- hmem (kind 60, engine->server) ----
std::vector<uint8_t> encode_hmem_impl(const Hmem& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"pinned", jmk_i((int64_t) m.pinned)});
        o.obj.push_back(std::pair<std::string, Json>{"whole", jmk_i((int64_t) m.whole)});
        {
        std::vector<Json> a;
        for (const int64_t x : m.slot_bytes) a.push_back(jmk_i(x));
        o.obj.push_back(std::pair<std::string, Json>{"slot_bytes", jmk_arr(a)});
        }
    return finish_frame(Hmem::msg_kind, dump(o), payload);
}
Hmem decode_hmem_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Hmem::msg_kind) throw wire_error("decode_hmem: kind " + std::to_string(h.kind) + " is not hmem's");
    Hmem m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_hmem: the header is not an object");
    {
        const Json* p = jget(o, "pinned");
        if (p == nullptr) throw wire_error("hmem: missing field 'pinned'");
        const Json& v = *p;
        m.pinned = jnum(v, "pinned");
    }
    {
        const Json* p = jget(o, "whole");
        if (p == nullptr) throw wire_error("hmem: missing field 'whole'");
        const Json& v = *p;
        m.whole = jnum(v, "whole");
    }
    {
        const Json* p = jget(o, "slot_bytes");
        if (p == nullptr) throw wire_error("hmem: missing field 'slot_bytes'");
        const Json& v = *p;
        m.slot_bytes = [](const Json& v) { if (v.t != Json::T::Arr) throw wire_error("hmem.slot_bytes: not an array"); std::vector<int64_t> r; for (const Json& x : v.arr) r.push_back(jnum(x, "slot_bytes")); return r; }(v);
    }
    return m;
}
// ---- kmem (kind 61, engine->server) ----
std::vector<uint8_t> encode_kmem_impl(const Kmem& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        {
        std::vector<Json> a;
        for (const int64_t x : m.devices) a.push_back(jmk_i(x));
        o.obj.push_back(std::pair<std::string, Json>{"devices", jmk_arr(a)});
        }
        {
        std::vector<Json> a;
        for (const int64_t x : m.totals) a.push_back(jmk_i(x));
        o.obj.push_back(std::pair<std::string, Json>{"totals", jmk_arr(a)});
        }
        {
        std::vector<Json> a;
        for (const int64_t x : m.frees) a.push_back(jmk_i(x));
        o.obj.push_back(std::pair<std::string, Json>{"frees", jmk_arr(a)});
        }
        {
        std::vector<Json> a;
        for (const int64_t x : m.givables) a.push_back(jmk_i(x));
        o.obj.push_back(std::pair<std::string, Json>{"givables", jmk_arr(a)});
        }
    return finish_frame(Kmem::msg_kind, dump(o), payload);
}
Kmem decode_kmem_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Kmem::msg_kind) throw wire_error("decode_kmem: kind " + std::to_string(h.kind) + " is not kmem's");
    Kmem m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_kmem: the header is not an object");
    {
        const Json* p = jget(o, "devices");
        if (p == nullptr) throw wire_error("kmem: missing field 'devices'");
        const Json& v = *p;
        m.devices = [](const Json& v) { if (v.t != Json::T::Arr) throw wire_error("kmem.devices: not an array"); std::vector<int64_t> r; for (const Json& x : v.arr) r.push_back(jnum(x, "devices")); return r; }(v);
    }
    {
        const Json* p = jget(o, "totals");
        if (p == nullptr) throw wire_error("kmem: missing field 'totals'");
        const Json& v = *p;
        m.totals = [](const Json& v) { if (v.t != Json::T::Arr) throw wire_error("kmem.totals: not an array"); std::vector<int64_t> r; for (const Json& x : v.arr) r.push_back(jnum(x, "totals")); return r; }(v);
    }
    {
        const Json* p = jget(o, "frees");
        if (p == nullptr) throw wire_error("kmem: missing field 'frees'");
        const Json& v = *p;
        m.frees = [](const Json& v) { if (v.t != Json::T::Arr) throw wire_error("kmem.frees: not an array"); std::vector<int64_t> r; for (const Json& x : v.arr) r.push_back(jnum(x, "frees")); return r; }(v);
    }
    {
        const Json* p = jget(o, "givables");
        if (p == nullptr) throw wire_error("kmem: missing field 'givables'");
        const Json& v = *p;
        m.givables = [](const Json& v) { if (v.t != Json::T::Arr) throw wire_error("kmem.givables: not an array"); std::vector<int64_t> r; for (const Json& x : v.arr) r.push_back(jnum(x, "givables")); return r; }(v);
    }
    return m;
}
// ---- bidle (kind 62, engine->server) ----
std::vector<uint8_t> encode_bidle_impl(const Bidle& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
    return finish_frame(Bidle::msg_kind, dump(o), payload);
}
Bidle decode_bidle_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bidle::msg_kind) throw wire_error("decode_bidle: kind " + std::to_string(h.kind) + " is not bidle's");
    Bidle m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bidle: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bidle: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    return m;
}
// ---- vram_report (kind 63, engine->server) ----
std::vector<uint8_t> encode_vram_report_impl(const VramReport& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        {
        Json ko = jmk_obj();
        for (const auto& [k, v] : m.entries) ko.obj.push_back(std::pair<std::string, Json>{k, jval_out(v)});
        o.obj.push_back(std::pair<std::string, Json>{"entries", ko});
        }
    return finish_frame(VramReport::msg_kind, dump(o), payload);
}
VramReport decode_vram_report_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != VramReport::msg_kind) throw wire_error("decode_vram_report: kind " + std::to_string(h.kind) + " is not vram_report's");
    VramReport m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_vram_report: the header is not an object");
    {
        const Json* p = jget(o, "entries");
        if (p == nullptr) throw wire_error("vram_report: missing field 'entries'");
        const Json& v = *p;
        m.entries = [](const Json& v) { if (v.t != Json::T::Obj) throw wire_error("vram_report.entries: not an object"); Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }(v);
    }
    return m;
}
// ---- vlent (kind 64, engine->server) ----
std::vector<uint8_t> encode_vlent_impl(const Vlent& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"free_mib", jmk_i((int64_t) m.free_mib)});
        o.obj.push_back(std::pair<std::string, Json>{"cache_mib", jmk_i((int64_t) m.cache_mib)});
    return finish_frame(Vlent::msg_kind, dump(o), payload);
}
Vlent decode_vlent_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Vlent::msg_kind) throw wire_error("decode_vlent: kind " + std::to_string(h.kind) + " is not vlent's");
    Vlent m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_vlent: the header is not an object");
    {
        const Json* p = jget(o, "free_mib");
        if (p == nullptr) throw wire_error("vlent: missing field 'free_mib'");
        const Json& v = *p;
        m.free_mib = jnum(v, "free_mib");
    }
    {
        const Json* p = jget(o, "cache_mib");
        if (p == nullptr) throw wire_error("vlent: missing field 'cache_mib'");
        const Json& v = *p;
        m.cache_mib = jnum(v, "cache_mib");
    }
    return m;
}
// ---- vreclaimed (kind 65, engine->server) ----
std::vector<uint8_t> encode_vreclaimed_impl(const Vreclaimed& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"cache_mib", jmk_i((int64_t) m.cache_mib)});
    return finish_frame(Vreclaimed::msg_kind, dump(o), payload);
}
Vreclaimed decode_vreclaimed_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Vreclaimed::msg_kind) throw wire_error("decode_vreclaimed: kind " + std::to_string(h.kind) + " is not vreclaimed's");
    Vreclaimed m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_vreclaimed: the header is not an object");
    {
        const Json* p = jget(o, "cache_mib");
        if (p == nullptr) throw wire_error("vreclaimed: missing field 'cache_mib'");
        const Json& v = *p;
        m.cache_mib = jnum(v, "cache_mib");
    }
    return m;
}
// ---- session (kind 66, engine->server) ----
std::vector<uint8_t> encode_session_impl(const Session& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"done", jmk_i((int64_t) m.done)});
        o.obj.push_back(std::pair<std::string, Json>{"total", jmk_i((int64_t) m.total)});
    return finish_frame(Session::msg_kind, dump(o), payload);
}
Session decode_session_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Session::msg_kind) throw wire_error("decode_session: kind " + std::to_string(h.kind) + " is not session's");
    Session m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_session: the header is not an object");
    {
        const Json* p = jget(o, "done");
        if (p == nullptr) throw wire_error("session: missing field 'done'");
        const Json& v = *p;
        m.done = jnum(v, "done");
    }
    {
        const Json* p = jget(o, "total");
        if (p == nullptr) throw wire_error("session: missing field 'total'");
        const Json& v = *p;
        m.total = jnum(v, "total");
    }
    return m;
}
// ---- swait (kind 67, engine->server) ----
std::vector<uint8_t> encode_swait_impl(const Swait& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"phase", jmk_s(m.phase)});
        o.obj.push_back(std::pair<std::string, Json>{"seconds", jmk_i((int64_t) m.seconds)});
    return finish_frame(Swait::msg_kind, dump(o), payload);
}
Swait decode_swait_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Swait::msg_kind) throw wire_error("decode_swait: kind " + std::to_string(h.kind) + " is not swait's");
    Swait m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_swait: the header is not an object");
    {
        const Json* p = jget(o, "phase");
        if (p == nullptr) throw wire_error("swait: missing field 'phase'");
        const Json& v = *p;
        m.phase = jstr(v, "phase");
    }
    {
        const Json* p = jget(o, "seconds");
        if (p == nullptr) throw wire_error("swait: missing field 'seconds'");
        const Json& v = *p;
        m.seconds = jnum(v, "seconds");
    }
    return m;
}
// ---- saved (kind 68, engine->server) ----
std::vector<uint8_t> encode_saved_impl(const Saved& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"entries", jmk_i((int64_t) m.entries)});
        o.obj.push_back(std::pair<std::string, Json>{"bytes", jmk_i((int64_t) m.bytes)});
        o.obj.push_back(std::pair<std::string, Json>{"ms", jmk_d(m.ms)});
    return finish_frame(Saved::msg_kind, dump(o), payload);
}
Saved decode_saved_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Saved::msg_kind) throw wire_error("decode_saved: kind " + std::to_string(h.kind) + " is not saved's");
    Saved m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_saved: the header is not an object");
    {
        const Json* p = jget(o, "entries");
        if (p == nullptr) throw wire_error("saved: missing field 'entries'");
        const Json& v = *p;
        m.entries = jnum(v, "entries");
    }
    {
        const Json* p = jget(o, "bytes");
        if (p == nullptr) throw wire_error("saved: missing field 'bytes'");
        const Json& v = *p;
        m.bytes = jnum(v, "bytes");
    }
    {
        const Json* p = jget(o, "ms");
        if (p == nullptr) throw wire_error("saved: missing field 'ms'");
        const Json& v = *p;
        m.ms = jreal(v, "ms");
    }
    return m;
}
// ---- restored (kind 69, engine->server) ----
std::vector<uint8_t> encode_restored_impl(const Restored& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"entries", jmk_i((int64_t) m.entries)});
        o.obj.push_back(std::pair<std::string, Json>{"bytes", jmk_i((int64_t) m.bytes)});
        o.obj.push_back(std::pair<std::string, Json>{"ms", jmk_d(m.ms)});
    return finish_frame(Restored::msg_kind, dump(o), payload);
}
Restored decode_restored_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Restored::msg_kind) throw wire_error("decode_restored: kind " + std::to_string(h.kind) + " is not restored's");
    Restored m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_restored: the header is not an object");
    {
        const Json* p = jget(o, "entries");
        if (p == nullptr) throw wire_error("restored: missing field 'entries'");
        const Json& v = *p;
        m.entries = jnum(v, "entries");
    }
    {
        const Json* p = jget(o, "bytes");
        if (p == nullptr) throw wire_error("restored: missing field 'bytes'");
        const Json& v = *p;
        m.bytes = jnum(v, "bytes");
    }
    {
        const Json* p = jget(o, "ms");
        if (p == nullptr) throw wire_error("restored: missing field 'ms'");
        const Json& v = *p;
        m.ms = jreal(v, "ms");
    }
    return m;
}
// ---- serr (kind 70, engine->server) ----
std::vector<uint8_t> encode_serr_impl(const Serr& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"kind", jmk_s(m.kind)});
        o.obj.push_back(std::pair<std::string, Json>{"published", jmk_b(m.published)});
        o.obj.push_back(std::pair<std::string, Json>{"msg", jmk_s(m.msg)});
    return finish_frame(Serr::msg_kind, dump(o), payload);
}
Serr decode_serr_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Serr::msg_kind) throw wire_error("decode_serr: kind " + std::to_string(h.kind) + " is not serr's");
    Serr m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_serr: the header is not an object");
    {
        const Json* p = jget(o, "kind");
        if (p == nullptr) throw wire_error("serr: missing field 'kind'");
        const Json& v = *p;
        m.kind = jstr(v, "kind");
    }
    {
        const Json* p = jget(o, "published");
        if (p == nullptr) throw wire_error("serr: missing field 'published'");
        const Json& v = *p;
        m.published = jbool(v, "published");
    }
    {
        const Json* p = jget(o, "msg");
        if (p == nullptr) throw wire_error("serr: missing field 'msg'");
        const Json& v = *p;
        m.msg = jstr(v, "msg");
    }
    return m;
}
// ---- paused (kind 71, engine->server) ----
std::vector<uint8_t> encode_paused_impl(const Paused& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"cause", jmk_s(m.cause)});
        o.obj.push_back(std::pair<std::string, Json>{"bytes", jmk_i((int64_t) m.bytes)});
    return finish_frame(Paused::msg_kind, dump(o), payload);
}
Paused decode_paused_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Paused::msg_kind) throw wire_error("decode_paused: kind " + std::to_string(h.kind) + " is not paused's");
    Paused m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_paused: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("paused: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "cause");
        if (p == nullptr) throw wire_error("paused: missing field 'cause'");
        const Json& v = *p;
        m.cause = jstr(v, "cause");
    }
    {
        const Json* p = jget(o, "bytes");
        if (p == nullptr) throw wire_error("paused: missing field 'bytes'");
        const Json& v = *p;
        m.bytes = jnum(v, "bytes");
    }
    return m;
}
// ---- resumed (kind 72, engine->server) ----
std::vector<uint8_t> encode_resumed_impl(const Resumed& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"paused_ms", jmk_i((int64_t) m.paused_ms)});
    return finish_frame(Resumed::msg_kind, dump(o), payload);
}
Resumed decode_resumed_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Resumed::msg_kind) throw wire_error("decode_resumed: kind " + std::to_string(h.kind) + " is not resumed's");
    Resumed m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_resumed: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("resumed: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "paused_ms");
        if (p == nullptr) throw wire_error("resumed: missing field 'paused_ms'");
        const Json& v = *p;
        m.paused_ms = jnum(v, "paused_ms");
    }
    return m;
}
// ---- bwait (kind 73, engine->server) ----
std::vector<uint8_t> encode_bwait_impl(const Bwait& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"reason", jmk_s(m.reason)});
    return finish_frame(Bwait::msg_kind, dump(o), payload);
}
Bwait decode_bwait_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bwait::msg_kind) throw wire_error("decode_bwait: kind " + std::to_string(h.kind) + " is not bwait's");
    Bwait m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bwait: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bwait: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "reason");
        if (p == nullptr) throw wire_error("bwait: missing field 'reason'");
        const Json& v = *p;
        m.reason = jstr(v, "reason");
    }
    return m;
}
// ---- bplace (kind 74, engine->server) ----
std::vector<uint8_t> encode_bplace_impl(const Bplace& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"mode", jmk_s(m.mode)});
        o.obj.push_back(std::pair<std::string, Json>{"tier", jmk_s(m.tier)});
    if (m.conv) {
        o.obj.push_back(std::pair<std::string, Json>{"conv", jmk_i((int64_t) *m.conv)});
    }
    return finish_frame(Bplace::msg_kind, dump(o), payload);
}
Bplace decode_bplace_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Bplace::msg_kind) throw wire_error("decode_bplace: kind " + std::to_string(h.kind) + " is not bplace's");
    Bplace m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_bplace: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("bplace: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "mode");
        if (p == nullptr) throw wire_error("bplace: missing field 'mode'");
        const Json& v = *p;
        m.mode = jstr(v, "mode");
    }
    {
        const Json* p = jget(o, "tier");
        if (p == nullptr) throw wire_error("bplace: missing field 'tier'");
        const Json& v = *p;
        m.tier = jstr(v, "tier");
    }
    {
        const Json* p = jget(o, "conv");
        if (p != nullptr) {
            const Json& v = *p;
            m.conv = jnum(v, "conv");
        }
    }
    return m;
}
// ---- conv_sent (kind 75, engine->server) ----
std::vector<uint8_t> encode_conv_sent_impl(const ConvSent& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"id", jmk_i((int64_t) m.id)});
        o.obj.push_back(std::pair<std::string, Json>{"ok", jmk_b(m.ok)});
        o.obj.push_back(std::pair<std::string, Json>{"file", jmk_s(m.file)});
        o.obj.push_back(std::pair<std::string, Json>{"held", jmk_i((int64_t) m.held)});
    return finish_frame(ConvSent::msg_kind, dump(o), payload);
}
ConvSent decode_conv_sent_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != ConvSent::msg_kind) throw wire_error("decode_conv_sent: kind " + std::to_string(h.kind) + " is not conv_sent's");
    ConvSent m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_conv_sent: the header is not an object");
    {
        const Json* p = jget(o, "id");
        if (p == nullptr) throw wire_error("conv_sent: missing field 'id'");
        const Json& v = *p;
        m.id = jnum(v, "id");
    }
    {
        const Json* p = jget(o, "ok");
        if (p == nullptr) throw wire_error("conv_sent: missing field 'ok'");
        const Json& v = *p;
        m.ok = jbool(v, "ok");
    }
    {
        const Json* p = jget(o, "file");
        if (p == nullptr) throw wire_error("conv_sent: missing field 'file'");
        const Json& v = *p;
        m.file = jstr(v, "file");
    }
    {
        const Json* p = jget(o, "held");
        if (p == nullptr) throw wire_error("conv_sent: missing field 'held'");
        const Json& v = *p;
        m.held = jnum(v, "held");
    }
    return m;
}
// ---- blp (kind 76, engine->server) ----
std::vector<uint8_t> encode_blp_impl(const Blp& m) {
    Json o = jmk_obj();
    std::vector<uint8_t> payload;
        o.obj.push_back(std::pair<std::string, Json>{"slot", jmk_i((int64_t) m.slot)});
        o.obj.push_back(std::pair<std::string, Json>{"lp", jmk_s(m.lp)});
    return finish_frame(Blp::msg_kind, dump(o), payload);
}
Blp decode_blp_impl(const std::vector<uint8_t>& frame) {
    RawHeader h = split_frame(frame);
    if (h.kind != Blp::msg_kind) throw wire_error("decode_blp: kind " + std::to_string(h.kind) + " is not blp's");
    Blp m;
    Json o = JsonParse(h.json).parse();
    if (o.t != Json::T::Obj) throw wire_error("decode_blp: the header is not an object");
    {
        const Json* p = jget(o, "slot");
        if (p == nullptr) throw wire_error("blp: missing field 'slot'");
        const Json& v = *p;
        m.slot = jnum(v, "slot");
    }
    {
        const Json* p = jget(o, "lp");
        if (p == nullptr) throw wire_error("blp: missing field 'lp'");
        const Json& v = *p;
        m.lp = jstr(v, "lp");
    }
    return m;
}

}   // namespace


RawHeader split_frame(const std::vector<uint8_t>& buf) {
    if (buf.size() < 5) throw wire_error("frame: shorter than the length + kind bytes");
    const uint32_t len = read_u32(buf.data());
    if (len > kMaxFrame) throw wire_error("frame: length " + std::to_string(len) + " over the cap");
    if ((size_t) len + 4 > buf.size()) throw wire_error("frame: truncated (length " + std::to_string(len) + ")");
    RawHeader h;
    h.kind = buf[4];
    h.token = h.kind == 1 || h.kind == 2;   // the kinds wire/schema.toml marks frame = "token"
    const size_t end = 4 + len;
    if (h.token) {
        if (len < 9) throw wire_error("token frame: header truncated");
        h.req = read_u32(buf.data() + 5);
        h.n = read_u16(buf.data() + 9);
        h.flags = read_u16(buf.data() + 11);
        if ((size_t) len != 9 + 4ull * h.n) throw wire_error("token frame: length is not 9 + 4*n");
        h.payload.assign(buf.begin() + 13, buf.begin() + 13 + 4ull * h.n);
        return h;
    }
    size_t p = 5;
    while (p < end && buf[p] != 0) ++p;
    if (p >= end) throw wire_error("header: no NUL terminator");
    h.json.assign(reinterpret_cast<const char*>(buf.data() + 5), p - 5);
    h.payload.assign(buf.begin() + p + 1, buf.begin() + end);
    return h;
}

std::vector<uint8_t> finish_frame(uint8_t kind, const std::string& header_json,
                                  const std::vector<uint8_t>& payload) {
    const uint32_t len = (uint32_t) (1 + header_json.size() + 1 + payload.size());
    // the cap binds ENCODE too, as it binds split_frame (decode) and Python's encode - refuse before any output
    // is built, so an over-cap message is a wire_error and never a giant frame on the wire (p5-wire-schema N2)
    if (len > kMaxFrame) throw wire_error("frame: " + std::to_string(len) + " bytes over the cap");
    std::vector<uint8_t> out;
    out.reserve(5 + header_json.size() + 1 + payload.size());
    put_u32(out, len);
    out.push_back(kind);
    out.insert(out.end(), header_json.begin(), header_json.end());
    out.push_back(0);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}


std::vector<uint8_t> encode_token(const Token& m) { return encode_token_impl(m); }
Token decode_token(const std::vector<uint8_t>& frame) { return decode_token_impl(frame); }
std::vector<uint8_t> encode_batch_token(const BatchToken& m) { return encode_batch_token_impl(m); }
BatchToken decode_batch_token(const std::vector<uint8_t>& frame) { return decode_batch_token_impl(frame); }
std::vector<uint8_t> encode_hello(const Hello& m) { return encode_hello_impl(m); }
Hello decode_hello(const std::vector<uint8_t>& frame) { return decode_hello_impl(frame); }
std::vector<uint8_t> encode_hello_ack(const HelloAck& m) { return encode_hello_ack_impl(m); }
HelloAck decode_hello_ack(const std::vector<uint8_t>& frame) { return decode_hello_ack_impl(frame); }
std::vector<uint8_t> encode_gen(const Gen& m) { return encode_gen_impl(m); }
Gen decode_gen(const std::vector<uint8_t>& frame) { return decode_gen_impl(frame); }
std::vector<uint8_t> encode_geni(const Geni& m) { return encode_geni_impl(m); }
Geni decode_geni(const std::vector<uint8_t>& frame) { return decode_geni_impl(frame); }
std::vector<uint8_t> encode_bgen(const Bgen& m) { return encode_bgen_impl(m); }
Bgen decode_bgen(const std::vector<uint8_t>& frame) { return decode_bgen_impl(frame); }
std::vector<uint8_t> encode_bgeni(const Bgeni& m) { return encode_bgeni_impl(m); }
Bgeni decode_bgeni(const std::vector<uint8_t>& frame) { return decode_bgeni_impl(frame); }
std::vector<uint8_t> encode_stop(const Stop& m) { return encode_stop_impl(m); }
Stop decode_stop(const std::vector<uint8_t>& frame) { return decode_stop_impl(frame); }
std::vector<uint8_t> encode_bstop(const Bstop& m) { return encode_bstop_impl(m); }
Bstop decode_bstop(const std::vector<uint8_t>& frame) { return decode_bstop_impl(frame); }
std::vector<uint8_t> encode_byield(const Byield& m) { return encode_byield_impl(m); }
Byield decode_byield(const std::vector<uint8_t>& frame) { return decode_byield_impl(frame); }
std::vector<uint8_t> encode_vram_target(const VramTarget& m) { return encode_vram_target_impl(m); }
VramTarget decode_vram_target(const std::vector<uint8_t>& frame) { return decode_vram_target_impl(frame); }
std::vector<uint8_t> encode_vlend(const Vlend& m) { return encode_vlend_impl(m); }
Vlend decode_vlend(const std::vector<uint8_t>& frame) { return decode_vlend_impl(frame); }
std::vector<uint8_t> encode_vreclaim(const Vreclaim& m) { return encode_vreclaim_impl(m); }
Vreclaim decode_vreclaim(const std::vector<uint8_t>& frame) { return decode_vreclaim_impl(frame); }
std::vector<uint8_t> encode_quit(const Quit& m) { return encode_quit_impl(m); }
Quit decode_quit(const std::vector<uint8_t>& frame) { return decode_quit_impl(frame); }
std::vector<uint8_t> encode_conv_out(const ConvOut& m) { return encode_conv_out_impl(m); }
ConvOut decode_conv_out(const std::vector<uint8_t>& frame) { return decode_conv_out_impl(frame); }
std::vector<uint8_t> encode_conv_in(const ConvIn& m) { return encode_conv_in_impl(m); }
ConvIn decode_conv_in(const std::vector<uint8_t>& frame) { return decode_conv_in_impl(frame); }
std::vector<uint8_t> encode_ready(const Ready& m) { return encode_ready_impl(m); }
Ready decode_ready(const std::vector<uint8_t>& frame) { return decode_ready_impl(frame); }
std::vector<uint8_t> encode_info(const Info& m) { return encode_info_impl(m); }
Info decode_info(const std::vector<uint8_t>& frame) { return decode_info_impl(frame); }
std::vector<uint8_t> encode_pp(const Pp& m) { return encode_pp_impl(m); }
Pp decode_pp(const std::vector<uint8_t>& frame) { return decode_pp_impl(frame); }
std::vector<uint8_t> encode_resume(const Resume& m) { return encode_resume_impl(m); }
Resume decode_resume(const std::vector<uint8_t>& frame) { return decode_resume_impl(frame); }
std::vector<uint8_t> encode_reused(const Reused& m) { return encode_reused_impl(m); }
Reused decode_reused(const std::vector<uint8_t>& frame) { return decode_reused_impl(frame); }
std::vector<uint8_t> encode_rhb(const Rhb& m) { return encode_rhb_impl(m); }
Rhb decode_rhb(const std::vector<uint8_t>& frame) { return decode_rhb_impl(frame); }
std::vector<uint8_t> encode_rdone(const Rdone& m) { return encode_rdone_impl(m); }
Rdone decode_rdone(const std::vector<uint8_t>& frame) { return decode_rdone_impl(frame); }
std::vector<uint8_t> encode_done(const Done& m) { return encode_done_impl(m); }
Done decode_done(const std::vector<uint8_t>& frame) { return decode_done_impl(frame); }
std::vector<uint8_t> encode_bdone(const Bdone& m) { return encode_bdone_impl(m); }
Bdone decode_bdone(const std::vector<uint8_t>& frame) { return decode_bdone_impl(frame); }
std::vector<uint8_t> encode_badm(const Badm& m) { return encode_badm_impl(m); }
Badm decode_badm(const std::vector<uint8_t>& frame) { return decode_badm_impl(frame); }
std::vector<uint8_t> encode_bq(const Bq& m) { return encode_bq_impl(m); }
Bq decode_bq(const std::vector<uint8_t>& frame) { return decode_bq_impl(frame); }
std::vector<uint8_t> encode_brp(const Brp& m) { return encode_brp_impl(m); }
Brp decode_brp(const std::vector<uint8_t>& frame) { return decode_brp_impl(frame); }
std::vector<uint8_t> encode_bra(const Bra& m) { return encode_bra_impl(m); }
Bra decode_bra(const std::vector<uint8_t>& frame) { return decode_bra_impl(frame); }
std::vector<uint8_t> encode_bre(const Bre& m) { return encode_bre_impl(m); }
Bre decode_bre(const std::vector<uint8_t>& frame) { return decode_bre_impl(frame); }
std::vector<uint8_t> encode_yielded(const Yielded& m) { return encode_yielded_impl(m); }
Yielded decode_yielded(const std::vector<uint8_t>& frame) { return decode_yielded_impl(frame); }
std::vector<uint8_t> encode_err(const Err& m) { return encode_err_impl(m); }
Err decode_err(const std::vector<uint8_t>& frame) { return decode_err_impl(frame); }
std::vector<uint8_t> encode_fatal(const Fatal& m) { return encode_fatal_impl(m); }
Fatal decode_fatal(const std::vector<uint8_t>& frame) { return decode_fatal_impl(frame); }
std::vector<uint8_t> encode_bstat(const Bstat& m) { return encode_bstat_impl(m); }
Bstat decode_bstat(const std::vector<uint8_t>& frame) { return decode_bstat_impl(frame); }
std::vector<uint8_t> encode_pstat(const Pstat& m) { return encode_pstat_impl(m); }
Pstat decode_pstat(const std::vector<uint8_t>& frame) { return decode_pstat_impl(frame); }
std::vector<uint8_t> encode_stat(const Stat& m) { return encode_stat_impl(m); }
Stat decode_stat(const std::vector<uint8_t>& frame) { return decode_stat_impl(frame); }
std::vector<uint8_t> encode_hmem(const Hmem& m) { return encode_hmem_impl(m); }
Hmem decode_hmem(const std::vector<uint8_t>& frame) { return decode_hmem_impl(frame); }
std::vector<uint8_t> encode_kmem(const Kmem& m) { return encode_kmem_impl(m); }
Kmem decode_kmem(const std::vector<uint8_t>& frame) { return decode_kmem_impl(frame); }
std::vector<uint8_t> encode_bidle(const Bidle& m) { return encode_bidle_impl(m); }
Bidle decode_bidle(const std::vector<uint8_t>& frame) { return decode_bidle_impl(frame); }
std::vector<uint8_t> encode_vram_report(const VramReport& m) { return encode_vram_report_impl(m); }
VramReport decode_vram_report(const std::vector<uint8_t>& frame) { return decode_vram_report_impl(frame); }
std::vector<uint8_t> encode_vlent(const Vlent& m) { return encode_vlent_impl(m); }
Vlent decode_vlent(const std::vector<uint8_t>& frame) { return decode_vlent_impl(frame); }
std::vector<uint8_t> encode_vreclaimed(const Vreclaimed& m) { return encode_vreclaimed_impl(m); }
Vreclaimed decode_vreclaimed(const std::vector<uint8_t>& frame) { return decode_vreclaimed_impl(frame); }
std::vector<uint8_t> encode_session(const Session& m) { return encode_session_impl(m); }
Session decode_session(const std::vector<uint8_t>& frame) { return decode_session_impl(frame); }
std::vector<uint8_t> encode_swait(const Swait& m) { return encode_swait_impl(m); }
Swait decode_swait(const std::vector<uint8_t>& frame) { return decode_swait_impl(frame); }
std::vector<uint8_t> encode_saved(const Saved& m) { return encode_saved_impl(m); }
Saved decode_saved(const std::vector<uint8_t>& frame) { return decode_saved_impl(frame); }
std::vector<uint8_t> encode_restored(const Restored& m) { return encode_restored_impl(m); }
Restored decode_restored(const std::vector<uint8_t>& frame) { return decode_restored_impl(frame); }
std::vector<uint8_t> encode_serr(const Serr& m) { return encode_serr_impl(m); }
Serr decode_serr(const std::vector<uint8_t>& frame) { return decode_serr_impl(frame); }
std::vector<uint8_t> encode_paused(const Paused& m) { return encode_paused_impl(m); }
Paused decode_paused(const std::vector<uint8_t>& frame) { return decode_paused_impl(frame); }
std::vector<uint8_t> encode_resumed(const Resumed& m) { return encode_resumed_impl(m); }
Resumed decode_resumed(const std::vector<uint8_t>& frame) { return decode_resumed_impl(frame); }
std::vector<uint8_t> encode_bwait(const Bwait& m) { return encode_bwait_impl(m); }
Bwait decode_bwait(const std::vector<uint8_t>& frame) { return decode_bwait_impl(frame); }
std::vector<uint8_t> encode_bplace(const Bplace& m) { return encode_bplace_impl(m); }
Bplace decode_bplace(const std::vector<uint8_t>& frame) { return decode_bplace_impl(frame); }
std::vector<uint8_t> encode_conv_sent(const ConvSent& m) { return encode_conv_sent_impl(m); }
ConvSent decode_conv_sent(const std::vector<uint8_t>& frame) { return decode_conv_sent_impl(frame); }
std::vector<uint8_t> encode_blp(const Blp& m) { return encode_blp_impl(m); }
Blp decode_blp(const std::vector<uint8_t>& frame) { return decode_blp_impl(frame); }
}   // namespace saguaro::wire
