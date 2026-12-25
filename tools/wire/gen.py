#!/usr/bin/env python3
"""tools/wire/gen.py - generate the wire codecs from wire/schema.toml: the one source of every
engine<->server message (PLAN-p5-wire-schema item 1, ref/ARCH-saguaro.md "Wire 3", D-006).

    python3 tools/wire/gen.py           (writes the generated files)
    python3 tools/wire/gen.py --check   (exit 1 while any generated file is not what the schema gives)

Emitted (never hand-edited - each carries a GENERATED header, and --check is CI's gate):
    runtime/wire/wire_gen.hpp / wire_gen.cpp   the C++ codec (namespace saguaro::wire)
    serve/wire/__init__.py / wire_gen.py       the Python codec (serve.wire)
    docs/WIRE.md                               the wire's documentation

The framing (ARCH "Wire 3"):  frame = u32 length | u8 kind | header | optional binary payload, all
little-endian, length counting the bytes after the length field.  The TOKEN kinds (schema messages with
frame = "token") carry the fixed binary header {u32 req, u16 n, u16 flags} + n x i32 and no JSON; every
other kind's header is a NUL-terminated UTF-8 JSON object whose optional integer "bin" is the payload's
byte count.  A bad length or kind fails loudly (wire_error / WireError): no resynchronisation.

Nothing switches to the wire yet: the interim text protocol stays in charge until P5's item 3
(EngineClient) wires these codecs in.  Item 2's two-stage startup handshake (hello / hello_ack,
D-006) rides these codecs; its libraries are serve/wire/handshake.py and runtime/wire/handshake.hpp.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import struct
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "wire" / "schema.toml"

GENERATED_NOTE = ("GENERATED - do not edit by hand:  python3 tools/wire/gen.py   "
                  "(--check verifies it against wire/schema.toml)")

TYPES = {"i32", "i64", "u16", "u32", "f64", "bool", "str", "tokens", "ints", "kv"}
DIRECTIONS = {"server->engine", "engine->server"}
NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

CPP_TYPE = {"i32": "int32_t", "i64": "int64_t", "u16": "uint16_t", "u32": "uint32_t",
            "f64": "double", "bool": "bool", "str": "std::string",
            "tokens": "std::vector<int32_t>", "ints": "std::vector<int64_t>", "kv": "Kv"}
RANGES = {"i32": (-(2 ** 31), 2 ** 31 - 1), "i64": (-(2 ** 63), 2 ** 63 - 1),
          "u16": (0, 2 ** 16 - 1), "u32": (0, 2 ** 32 - 1)}
INT_TYPES = {"i32", "i64", "u16", "u32"}

# A schema field name that is a C++ keyword gets a "_" on the C++ side only (today's lines call it
# `new=`; the JSON key and the Python field keep the schema's name).
CPP_KEYWORDS = {"alignas", "alignof", "and", "and_eq", "asm", "bitand", "bitor", "compl", "not",
                "not_eq", "or", "or_eq", "xor", "xor_eq", "new", "delete", "class", "default",
                "operator", "template", "typename", "try", "this", "explicit", "virtual", "friend",
                "public", "private", "protected", "register", "sizeof", "static", "struct",
                "switch", "case", "const", "constexpr", "continue", "if", "else", "for", "while",
                "do", "return", "break", "goto", "namespace", "using", "typedef", "union", "enum",
                "extern", "volatile", "mutable", "inline", "auto", "bool", "char", "short", "int",
                "long", "float", "double", "signed", "unsigned", "void", "true", "false",
                "nullptr", "typeid", "dynamic_cast", "static_cast", "reinterpret_cast",
                "const_cast", "export", "asm", "volatile"}


def cn(n: str) -> str:
    """The C++ member name for a schema field name."""
    return n + "_" if n in CPP_KEYWORDS else n


class SchemaError(Exception):
    pass


class Message:
    def __init__(self, name: str, kind: int, direction: str, frame: str, line: str,
                 note: str, fields: list):
        self.name, self.kind, self.direction = name, kind, direction
        self.frame, self.line, self.note = frame, line, note
        self.fields = fields          # list of (name, type, optional)
        self.token_frame = frame == "token"

    @property
    def binary_field(self):
        toks = [f for f in self.fields if f[1] == "tokens"]
        return toks[0] if toks else None

    def cpp_struct(self) -> str:
        return "".join(part[:1].upper() + part[1:] for part in self.name.split("_"))


class Schema:
    def __init__(self, data: dict, raw: bytes):
        self.name = data["meta"]["name"]
        self.proto = int(data["meta"]["proto"])
        self.hash = "sha256:" + hashlib.sha256(raw).hexdigest()
        self.messages = []
        seen_names, seen_kinds = set(), set()
        for m in data["message"]:
            name, kind = m["name"], int(m["kind"])
            direction, frame = m["direction"], m.get("frame", "json")
            if not NAME_RE.match(name):
                raise SchemaError(f"message name {name!r} is not [a-z0-9_]+")
            if name in seen_names:
                raise SchemaError(f"message {name!r} appears twice")
            if not 1 <= kind <= 255:
                raise SchemaError(f"message {name!r}: kind {kind} is not a u8")
            if kind in seen_kinds:
                raise SchemaError(f"kind {kind} is used twice ({name!r})")
            if direction not in DIRECTIONS:
                raise SchemaError(f"message {name!r}: direction {direction!r}")
            if frame not in {"json", "token"}:
                raise SchemaError(f"message {name!r}: frame {frame!r} is not json|token")
            seen_names.add(name)
            seen_kinds.add(kind)
            fields, fnames = [], set()
            for f in m.get("field", []):
                fname, ftype = f["name"], f["type"]
                if not NAME_RE.match(fname):
                    raise SchemaError(f"message {name!r}: field name {fname!r}")
                if fname in fnames:
                    raise SchemaError(f"message {name!r}: field {fname!r} appears twice")
                if ftype not in TYPES:
                    raise SchemaError(f"message {name!r}: field {fname!r} type {ftype!r}")
                fnames.add(fname)
                fields.append((fname, ftype, bool(f.get("optional", False))))
            if sum(1 for _, t, _ in fields if t == "tokens") > 1:
                raise SchemaError(f"message {name!r} carries more than one binary payload")
            if "bin" in fnames and any(t == "tokens" for _, t, _ in fields):
                raise SchemaError(f"message {name!r}: field 'bin' collides with the framing's own "
                                  "payload-length key")
            if frame == "token":
                spec = [(n, t, o) for n, t, o in fields]
                if spec != [("req", "u32", False), ("tokens", "tokens", False), ("flags", "u16", False)]:
                    raise SchemaError(f"token-frame message {name!r} must carry exactly "
                                      "req:u32, tokens:tokens, flags:u16")
            self.messages.append(Message(name, kind, direction, frame, m.get("line", ""),
                                         m.get("note", ""), fields))
        self.messages.sort(key=lambda m: m.kind)
        self.token_kinds = [m.kind for m in self.messages if m.token_frame]

    def by_name(self, name: str) -> Message:
        for m in self.messages:
            if m.name == name:
                return m
        raise SchemaError(f"no message {name!r}")


# --------------------------------------------------------------------- C++ support code (emitted once)

# The anonymous-namespace support: the minimal JSON, the value helpers and the token-frame writer.
CPP_ANON = r"""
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
"""

# The public framing (declared in wire_gen.hpp, so it lives at namespace scope, not in the anonymous one).
CPP_PUBLIC = r"""
RawHeader split_frame(const std::vector<uint8_t>& buf) {
    if (buf.size() < 5) throw wire_error("frame: shorter than the length + kind bytes");
    const uint32_t len = read_u32(buf.data());
    if (len > kMaxFrame) throw wire_error("frame: length " + std::to_string(len) + " over the cap");
    if ((size_t) len + 4 > buf.size()) throw wire_error("frame: truncated (length " + std::to_string(len) + ")");
    RawHeader h;
    h.kind = buf[4];
    h.token = __TOKEN_KIND_TEST__;   // the kinds wire/schema.toml marks frame = "token"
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
"""

CPP_HEADER_TOP = r"""// runtime/wire/wire_gen.hpp - the wire codecs, generated from wire/schema.toml.
//
// __GENERATED__
//
// The one source of every engine<->server message (ref/ARCH-saguaro.md "Wire 3", D-006): this header
// carries one struct per schema message, its frame encoder and its frame decoder, the framing itself
// (u32 length | u8 kind | header | optional binary payload, little-endian) and the schema's hash -
// the handshake (P5 item 2) compares it on both sides (ERR-12).  Nothing switches to the wire yet:
// the interim text protocol stays in charge until EngineClient (P5 item 3) lands.
//
// A bad length or kind throws wire_error - loudly, never silently resynchronised (ARCH 1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace saguaro::wire {

/// The schema's protocol version and content hash (sha256 of wire/schema.toml): both sides check them
/// at the handshake; a mismatch stops the load with both values (ERR-12).
inline constexpr int proto = __PROTO__;
inline constexpr const char* schema_hash = "__HASH__";
inline constexpr const char* schema_name = "__NAME__";

/// The largest frame the decoders accept (a length over it, or a frame shorter than its length, fails).
inline constexpr uint32_t kMaxFrame = 1u << 28;

/// A bad frame: a bad length, an unknown kind, a truncated or wrongly typed header.  Thrown, never
/// swallowed: the protocol fd pair is rebuilt after one (ARCH 1, "Protocol fd").
class wire_error : public std::runtime_error {
public:
    explicit wire_error(const std::string& what) : std::runtime_error(what) {}
};

/// One k=v value (today's INFO / STAT lines): an integer, a real, a bool or a string.
struct Value {
    enum class T { Int, Real, Bool, Str };
    T t = T::Int;
    int64_t i = 0;
    double d = 0.0;
    bool b = false;
    std::string s;
};

using Kv = std::map<std::string, Value>;

/// A frame split into its parts, without the schema's types: kind, and for the TOKEN kinds the fixed
/// binary header {req, n, flags} + payload, for the JSON kinds the header's text + payload.
struct RawHeader {
    uint8_t kind = 0;
    bool token = false;       // the frame is a TOKEN frame (schema kinds 1-2)
    uint32_t req = 0;         //   TOKEN: the request id
    uint16_t n = 0;           //   TOKEN: the token count
    uint16_t flags = 0;       //   TOKEN: flags (batch_token: the slot)
    std::string json;         //   JSON kinds: the header object's text (NUL stripped)
    std::vector<uint8_t> payload;
};

__MESSAGES__

// ---- the framing (implemented in wire_gen.cpp) ----

/// Split one frame (exactly its bytes, length field first) into its parts; wire_error on a bad frame.
RawHeader split_frame(const std::vector<uint8_t>& buf);

/// Assemble one JSON-header frame: kind + NUL-terminated header + payload, the length in front.
std::vector<uint8_t> finish_frame(uint8_t kind, const std::string& header_json,
                                  const std::vector<uint8_t>& payload);

__DECLS__

}   // namespace saguaro::wire
"""

CPP_CPP_TOP = r"""// runtime/wire/wire_gen.cpp - the wire codecs, generated from wire/schema.toml.
//
// __GENERATED__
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

__ANON__

__MESSAGES_IMPL__

}   // namespace

__PUBLIC__

__PUBLIC_IMPL__
}   // namespace saguaro::wire
"""

PYTHON_TOP = '''"""__PKG__/wire_gen.py - the wire codecs, generated from wire/schema.toml.

__GENERATED__

The one source of every engine<->server message (ref/ARCH-saguaro.md "Wire 3", D-006): PROTO and
SCHEMA_HASH are the handshake's two check values (ERR-12), MESSAGES the schema's messages, and
encode()/decode_frame() the codec.  The framing: frame = u32 length | u8 kind | header | optional
binary payload, little-endian, length counting the bytes after the length field; the TOKEN kinds
carries the fixed binary header {u32 req, u16 n, u16 flags} + n x i32 and no JSON, every other kind a
NUL-terminated UTF-8 JSON object whose optional integer "bin" is the payload's byte count.

Nothing switches to the wire yet: the interim text protocol stays in charge until EngineClient (P5
item 3) lands.  A bad frame raises WireError - loudly, never silently resynchronised (ARCH 1).
"""
from __future__ import annotations

import json as _json
import struct as _struct

# __GENERATED_NOTE__

PROTO = __PROTO__
SCHEMA_NAME = "__NAME__"
SCHEMA_HASH = "__HASH__"

#: the largest frame the decoder accepts
MAX_FRAME = 1 << 28


class WireError(Exception):
    """A bad frame: a bad length, an unknown kind, a truncated or wrongly typed header."""


class Field:
    __slots__ = ("name", "type", "optional")

    def __init__(self, name, type_, optional):
        self.name = name
        self.type = type_
        self.optional = optional

    def __repr__(self):
        return f"Field({self.name!r}, {self.type!r}, optional={self.optional})"


class Message:
    __slots__ = ("name", "kind", "direction", "frame", "line", "note", "fields")

    def __init__(self, name, kind, direction, frame, line, note, fields):
        self.name = name
        self.kind = kind
        self.direction = direction
        self.frame = frame
        self.line = line
        self.note = note
        self.fields = tuple(fields)

    @property
    def token_frame(self) -> bool:
        return self.frame == "token"

    def __repr__(self):
        return f"Message({self.name!r}, kind={self.kind}, {self.direction})"


__MESSAGES_PY__

BY_KIND = {m.kind: m for m in MESSAGES}
BY_NAME = {m.name: m for m in MESSAGES}


def _check_int(v, lo, hi, who):
    if isinstance(v, bool) or not isinstance(v, int):
        raise WireError(f"{who}: {v!r} is not an integer")
    if not lo <= v <= hi:
        raise WireError(f"{who}: {v} out of range")
    return v


def _encode_value(v, who):
    """One k=v value: i64 | f64 | bool | str (today's INFO lines' values)."""
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        _check_int(v, -(2 ** 63), 2 ** 63 - 1, who)
        return v
    if isinstance(v, float):
        return v
    if isinstance(v, str):
        return v
    raise WireError(f"{who}: {v!r} is not an i64 | f64 | bool | str")


def encode(name, obj):
    """One message into one frame: encode("bgen", {"slot": 3, ...}) -> bytes."""
    m = BY_NAME.get(name)
    if m is None:
        raise WireError(f"no message {name!r} in the schema")
    if not isinstance(obj, dict):
        raise WireError(f"{name}: the message is an object, got {type(obj).__name__}")
    if m.token_frame:
        req = _check_int(obj.get("req"), 0, 2 ** 32 - 1, f"{name}.req")
        tokens = obj.get("tokens")
        if not isinstance(tokens, (list, tuple)):
            raise WireError(f"{name}.tokens: the token ids are a list")
        toks = [_check_int(t, -(2 ** 31), 2 ** 31 - 1, f"{name}.tokens") for t in tokens]
        flags = _check_int(obj.get("flags"), 0, 2 ** 16 - 1, f"{name}.flags")
        return _struct.pack("<IBIHH", 9 + 4 * len(toks), m.kind, req, len(toks), flags) \\
            + _struct.pack(f"<{len(toks)}i", *toks)
    header, payload = {}, b""
    for f in m.fields:
        who = f"{name}.{f.name}"
        if f.name not in obj:
            if not f.optional:
                raise WireError(f"{name}: missing field {f.name!r}")
            continue
        v = obj[f.name]
        if v is None:
            if not f.optional:
                raise WireError(f"{name}: missing field {f.name!r}")
            continue
        if f.type in ("i32", "i64", "u16", "u32"):
            lo, hi = {"i32": (-(2 ** 31), 2 ** 31 - 1), "i64": (-(2 ** 63), 2 ** 63 - 1),
                      "u16": (0, 2 ** 16 - 1), "u32": (0, 2 ** 32 - 1)}[f.type]
            header[f.name] = _check_int(v, lo, hi, who)
        elif f.type == "f64":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise WireError(f"{who}: {v!r} is not a number")
            header[f.name] = float(v)
        elif f.type == "bool":
            if not isinstance(v, bool):
                raise WireError(f"{who}: {v!r} is not a bool")
            header[f.name] = v
        elif f.type == "str":
            if not isinstance(v, str):
                raise WireError(f"{who}: {v!r} is not a string")
            header[f.name] = v
        elif f.type == "tokens":
            if not isinstance(v, (list, tuple)):
                raise WireError(f"{who}: the token ids are a list")
            toks = [_check_int(t, -(2 ** 31), 2 ** 31 - 1, who) for t in v]
            header["bin"] = 4 * len(toks)
            payload = _struct.pack(f"<{len(toks)}i", *toks)
        elif f.type == "ints":
            if not isinstance(v, (list, tuple)):
                raise WireError(f"{who}: the values are a list")
            header[f.name] = [_check_int(t, -(2 ** 63), 2 ** 63 - 1, who) for t in v]
        elif f.type == "kv":
            if not isinstance(v, dict):
                raise WireError(f"{who}: the k=v entries are an object")
            header[f.name] = {str(k): _encode_value(x, f"{who}[{k}]") for k, x in v.items()}
        else:   # pragma: no cover - the generator rejects unknown types first
            raise WireError(f"{who}: unknown type {f.type!r}")
    text = _json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    length = 1 + len(text) + 1 + len(payload)
    if length > MAX_FRAME:
        raise WireError(f"{name}: frame of {length} bytes over the cap")
    return _struct.pack("<I", length) + bytes((m.kind,)) + text + b"\\0" + payload


def _tokens_from_payload(m, payload):
    if len(payload) % 4:
        raise WireError(f"{m.name}: payload of {len(payload)} bytes is not whole i32 tokens")
    return list(_struct.unpack(f"<{len(payload) // 4}i", payload))


def decode_frame(data):
    """One frame (its bytes, length field first) into (message name, fields dict); WireError on a bad
    frame.  Optional fields absent from the header stay out of the dict; unknown header keys are
    dropped (the typed view of the message)."""
    if len(data) < 5:
        raise WireError("frame: shorter than the length + kind bytes")
    (length,) = _struct.unpack_from("<I", data, 0)
    if length > MAX_FRAME:
        raise WireError(f"frame: length {length} over the cap")
    if len(data) < 4 + length:
        raise WireError(f"frame: truncated (length {length}, {len(data) - 5} bytes given)")
    kind = data[4]
    m = BY_KIND.get(kind)
    if m is None:
        raise WireError(f"frame: unknown kind {kind}")
    end = 4 + length
    if m.token_frame:
        if length < 9:
            raise WireError("token frame: header truncated")
        req, n, flags = _struct.unpack_from("<IHH", data, 5)
        if length != 9 + 4 * n:
            raise WireError(f"token frame: length is not 9 + 4*n ({length} != {9 + 4 * n})")
        tokens = list(_struct.unpack_from(f"<{n}i", data, 13))
        return m.name, {"req": req, "tokens": tokens, "flags": flags}
    nul = data.find(b"\\0", 5, end)
    if nul < 0:
        raise WireError("header: no NUL terminator")
    try:
        header = _json.loads(data[5:nul].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise WireError(f"header: {e}") from e
    if not isinstance(header, dict):
        raise WireError("header: the JSON object is expected")
    payload = data[nul + 1:end]
    out = {}
    for f in m.fields:
        if f.type == "tokens":
            if "bin" in header:
                bin_len = header["bin"]
                if not isinstance(bin_len, int) or isinstance(bin_len, bool) or bin_len != len(payload):
                    raise WireError(f"{m.name}.bin: {bin_len!r} does not match the {len(payload)}-byte payload")
            out[f.name] = _tokens_from_payload(m, payload)
            continue
        if f.name not in header:
            if not f.optional:
                raise WireError(f"{m.name}: missing field {f.name!r}")
            continue
        v = header[f.name]
        who = f"{m.name}.{f.name}"
        if f.type in ("i32", "i64", "u16", "u32"):
            lo, hi = {"i32": (-(2 ** 31), 2 ** 31 - 1), "i64": (-(2 ** 63), 2 ** 63 - 1),
                      "u16": (0, 2 ** 16 - 1), "u32": (0, 2 ** 32 - 1)}[f.type]
            out[f.name] = _check_int(v, lo, hi, who)
        elif f.type == "f64":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise WireError(f"{who}: {v!r} is not a number")
            out[f.name] = float(v)
        elif f.type == "bool":
            if not isinstance(v, bool):
                raise WireError(f"{who}: {v!r} is not a bool")
            out[f.name] = v
        elif f.type == "str":
            if not isinstance(v, str):
                raise WireError(f"{who}: {v!r} is not a string")
            out[f.name] = v
        elif f.type == "ints":
            if not isinstance(v, list):
                raise WireError(f"{who}: the values are a list")
            out[f.name] = [_check_int(t, -(2 ** 63), 2 ** 63 - 1, who) for t in v]
        elif f.type == "kv":
            if not isinstance(v, dict):
                raise WireError(f"{who}: the k=v entries are an object")
            kv = {}
            for k, x in v.items():
                if isinstance(x, bool) or isinstance(x, (int, float, str)):
                    if isinstance(x, int) and not isinstance(x, bool):
                        _check_int(x, -(2 ** 63), 2 ** 63 - 1, f"{who}[{k}]")
                    kv[str(k)] = x
                else:
                    raise WireError(f"{who}[{k}]: {x!r} is not an i64 | f64 | bool | str")
            out[f.name] = kv
        else:   # pragma: no cover - the generator rejects unknown types first
            raise WireError(f"{who}: unknown type {f.type!r}")
    return m.name, out


def decode(data):
    """decode_frame's (name, dict) with the name checked against nothing - the pair is the codec's
    whole answer.  Kept as the single entry the tests and the fuzzer drive."""
    return decode_frame(data)
'''


def gen_cpp(schema: Schema) -> tuple[str, str]:
    decls, structs = [], []
    for m in schema.messages:
        st = m.cpp_struct()
        structs.append(f"/// {m.note}\n/// Today's line:  {m.line}\nstruct {st} {{\n"
                       + "".join(f"    { CPP_TYPE[t] if not o else 'std::optional<' + CPP_TYPE[t] + '>' } {cn(n)};\n"
                                 for n, t, o in m.fields)
                       + f"    static constexpr uint8_t msg_kind = {m.kind};\n"
                       + f"    static constexpr const char* msg_name = \"{m.name}\";\n}};\n")
        decls.append(f"std::vector<uint8_t> encode_{m.name}(const {st}& m);")
        decls.append(f"{st} decode_{m.name}(const std::vector<uint8_t>& frame);")
    top = (CPP_HEADER_TOP.replace("__GENERATED__", GENERATED_NOTE)
           .replace("__PROTO__", str(schema.proto))
           .replace("__HASH__", schema.hash)
           .replace("__NAME__", schema.name)
           .replace("__MESSAGES__", "\n".join(structs))
           .replace("__DECLS__", "\n".join("    " + d for d in decls)))

    impl, pub = [], []
    for m in schema.messages:
        impl.append(gen_cpp_message(m))
        st = m.cpp_struct()
        pub.append(f"std::vector<uint8_t> encode_{m.name}(const {st}& m) {{ return encode_{m.name}_impl(m); }}")
        pub.append(f"{st} decode_{m.name}(const std::vector<uint8_t>& frame) {{ return decode_{m.name}_impl(frame); }}")
    token_test = " || ".join(f"h.kind == {k}" for k in schema.token_kinds) or "false"
    cpp = (CPP_CPP_TOP.replace("__GENERATED__", GENERATED_NOTE)
           .replace("__MESSAGES_IMPL__", "\n".join(impl))
           .replace("__PUBLIC_IMPL__", "\n".join(pub))
           .replace("__PUBLIC__", CPP_PUBLIC.replace("__TOKEN_KIND_TEST__", token_test))
           .replace("__ANON__", CPP_ANON))
    return top, cpp


def gen_cpp_message(m: Message) -> str:
    st = m.cpp_struct()
    out = [f"// ---- {m.name} (kind {m.kind}, {m.direction}) ----"]
    # ---- encode ----
    pname = " m" if m.fields else ""
    out.append(f"std::vector<uint8_t> encode_{m.name}_impl(const {st}&{pname}) {{")
    if m.token_frame:
        out.append(f"    return token_frame_as({st}::msg_kind, m.req, m.tokens, m.flags);")
        out.append("}")
    else:
        out.append("    Json o = jmk_obj();")
        out.append("    std::vector<uint8_t> payload;")
        for n, t, o in m.fields:
            acc = f"m.{cn(n)}"
            val = f"*{acc}" if o else acc          # an optional field writes only its value
            if t == "tokens":
                out.append("    {")
                out.append(f"        for (const int32_t x : {acc}) put_i32(payload, x);")
                out.append("        o.obj.push_back(std::pair<std::string, Json>{\"bin\", jmk_i((int64_t) payload.size())});")
                out.append("    }")
                continue
            if o:
                out.append(f"    if ({acc}) {{")
            if t in INT_TYPES:
                out.append(f"        o.obj.push_back(std::pair<std::string, Json>{{\"{n}\", jmk_i((int64_t) {val})}});")
            elif t == "f64":
                out.append(f"        o.obj.push_back(std::pair<std::string, Json>{{\"{n}\", jmk_d({val})}});")
            elif t == "bool":
                out.append(f"        o.obj.push_back(std::pair<std::string, Json>{{\"{n}\", jmk_b({val})}});")
            elif t == "str":
                out.append(f"        o.obj.push_back(std::pair<std::string, Json>{{\"{n}\", jmk_s({val})}});")
            elif t == "ints":
                out.append("        {")
                out.append("        std::vector<Json> a;")
                out.append(f"        for (const int64_t x : {val}) a.push_back(jmk_i(x));")
                out.append(f"        o.obj.push_back(std::pair<std::string, Json>{{\"{n}\", jmk_arr(a)}});")
                out.append("        }")
            elif t == "kv":
                out.append("        {")
                out.append("        Json ko = jmk_obj();")
                out.append(f"        for (const auto& [k, v] : {val}) ko.obj.push_back(std::pair<std::string, Json>{{k, jval_out(v)}});")
                out.append(f"        o.obj.push_back(std::pair<std::string, Json>{{\"{n}\", ko}});")
                out.append("        }")
            if o:
                out.append("    }")
        out.append("    return finish_frame(" + st + "::msg_kind, dump(o), payload);")
        out.append("}")
    # ---- decode ----
    out.append(f"{st} decode_{m.name}_impl(const std::vector<uint8_t>& frame) {{")
    out.append("    RawHeader h = split_frame(frame);")
    out.append(f"    if (h.kind != {st}::msg_kind) throw wire_error(\"decode_{m.name}: kind \" + std::to_string(h.kind) + \" is not {m.name}'s\");")
    out.append(f"    {st} m;")
    if m.token_frame:
        out.append("    m.req = h.req;")
        out.append("    m.flags = h.flags;")
        out.append("    m.tokens.resize(h.n);")
        out.append("    for (size_t k = 0; k < h.n; ++k) {")
        out.append("        int32_t v;")
        out.append("        std::memcpy(&v, h.payload.data() + k * 4, 4);")
        out.append("        m.tokens[k] = v;")
        out.append("    }")
        out.append("    return m;")
        out.append("}")
        return "\n".join(out)
    out.append("    Json o = JsonParse(h.json).parse();")
    out.append(f"    if (o.t != Json::T::Obj) throw wire_error(\"decode_{m.name}: the header is not an object\");")
    for n, t, o in m.fields:
        acc = f"m.{cn(n)}"
        if t == "tokens":
            out.append("    {")
            out.append("        const Json* bin = jget(o, \"bin\");")
            out.append(f"        if (bin != nullptr && jnum(*bin, \"bin\") != (int64_t) h.payload.size())")
            out.append(f"            throw wire_error(\"{m.name}.bin: the header's bin does not match the payload\");")
            out.append(f"        m.{cn(n)}.resize(h.payload.size() / 4);")
            out.append(f"        for (size_t k = 0; k < m.{cn(n)}.size(); ++k) {{")
            out.append("            int32_t v;")
            out.append("            std::memcpy(&v, h.payload.data() + k * 4, 4);")
            out.append(f"            m.{cn(n)}[k] = v;")
            out.append("        }")
            out.append("    }")
            continue
        if t in INT_TYPES:
            get = f"jnum(v, \"{n}\")"
        elif t == "f64":
            get = f"jreal(v, \"{n}\")"
        elif t == "bool":
            get = f"jbool(v, \"{n}\")"
        elif t == "str":
            get = f"jstr(v, \"{n}\")"
        elif t == "ints":
            get = (f"[](const Json& v) {{ if (v.t != Json::T::Arr) throw wire_error(\"{m.name}.{n}: not an array\");"
                   f" std::vector<int64_t> r; for (const Json& x : v.arr) r.push_back(jnum(x, \"{n}\")); return r; }}(v)")
        elif t == "kv":
            get = (f"[](const Json& v) {{ if (v.t != Json::T::Obj) throw wire_error(\"{m.name}.{n}: not an object\");"
                   f" Kv r; for (const auto& [k, x] : v.obj) r.emplace(k, jval(x, k.c_str())); return r; }}(v)")
        else:   # pragma: no cover
            raise SchemaError(f"field type {t}")
        out.append("    {")
        out.append(f"        const Json* p = jget(o, \"{n}\");")
        if o:
            out.append("        if (p != nullptr) {")
            out.append("            const Json& v = *p;")
            out.append(f"            {acc} = {get};")
            out.append("        }")
        else:
            out.append(f"        if (p == nullptr) throw wire_error(\"{m.name}: missing field '{n}'\");")
            out.append("        const Json& v = *p;")
            out.append(f"        {acc} = {get};")
        out.append("    }")
    out.append("    return m;")
    out.append("}")
    return "\n".join(out)


def gen_python(schema: Schema) -> tuple[str, str]:
    msgs = []
    for m in schema.messages:
        fields = "".join(
            f"    Field({n!r}, {t!r}, {o!r}),\n" for n, t, o in m.fields)
        msgs.append(
            f"Message(\n"
            f"    {m.name!r}, {m.kind}, {m.direction!r}, {m.frame!r},\n"
            f"    {m.line!r},\n"
            f"    {m.note!r},\n"
            f"    (\n{fields}    ),\n"
            f")")
    py = (PYTHON_TOP.replace("__GENERATED_NOTE__", GENERATED_NOTE)
          .replace("__GENERATED__", GENERATED_NOTE)
          .replace("__PKG__", "serve/wire")
          .replace("__PROTO__", str(schema.proto))
          .replace("__HASH__", schema.hash)
          .replace("__NAME__", schema.name)
          .replace("__MESSAGES_PY__", "MESSAGES = [\n" + ",\n".join(msgs) + "\n]"))
    init = ('"""serve/wire - the generated engine<->server wire codecs (wire/schema.toml is the source).\n\n'
            + GENERATED_NOTE + '\n\nNothing switches to the wire yet (PLAN-p5-handshake): the interim text\n'
            'protocol stays in charge until P5\'s item 3 (EngineClient) wires these codecs in; the\n'
            'two-stage startup handshake (D-006) lives in serve/wire/handshake.py.\n"""\n'
            "from .wire_gen import (MAX_FRAME, BY_KIND, BY_NAME, MESSAGES, Field, Message, PROTO,\n"
            "                       SCHEMA_HASH, SCHEMA_NAME, WireError, decode, decode_frame, encode)\n\n"
            "__all__ = [\"MAX_FRAME\", \"BY_KIND\", \"BY_NAME\", \"MESSAGES\", \"Field\", \"Message\",\n"
            "           \"PROTO\", \"SCHEMA_HASH\", \"SCHEMA_NAME\", \"WireError\", \"decode\",\n"
            "           \"decode_frame\", \"encode\"]\n")
    return py, init


def gen_docs(schema: Schema) -> str:
    out = [f"# WIRE - the engine<->server message schema",
           "",
           f"__GENERATED_NOTE__ (from `wire/schema.toml`, {schema.name} proto {schema.proto},",
           f"`{schema.hash}` - the handshake compares proto and hash on both sides; a mismatch stops",
           "the load with both values (ERR-12)).",
           "",
           "One engine process per loaded model, driven by the server over a private pipe pair, framed",
           "messages (ref/ARCH-saguaro.md section 1, D-006).  **Nothing switches to this wire yet**:",
           "the interim text protocol (ARCH 1.2) stays in charge until P5's item 3 (EngineClient) lands.",
           "The messages below are what that interim protocol carries today, listed from",
           "serve/qfn_engine.py's line parser and the engine's protocol_out writers - plus the two",
           "startup-handshake messages (`hello`, `hello_ack`, D-006, PLAN-p5-handshake), which no line",
           "protocol carries today; their libraries are `serve/wire/handshake.py` and",
           "`runtime/wire/handshake.hpp`, not yet called by the live engine.",
           "",
           "## Framing",
           "",
           "```",
           "frame   = u32 length | u8 kind | header | optional binary payload   (little-endian)",
           "          length counts the bytes AFTER the length field: kind + header + payload.",
           "TOKEN   (the hot message; kinds 1-2): fixed binary header {u32 req, u16 n, u16 flags}",
           "          + n x i32; no JSON.",
           "others: the header is a NUL-terminated UTF-8 JSON object; when the message carries a",
           "          binary payload (its one \"tokens\" field) the object holds the integer",
           "          \"bin\" = the payload's byte count, and the payload follows the NUL.",
           "```",
           "",
           "A bad length or an unknown kind fails loudly (`wire_error` / `WireError`); there is no",
           "resynchronisation - the protocol fd pair is rebuilt (ARCH 1, \"Protocol fd\").",
           "",
           "## Messages",
           "",
           "| kind | message | direction | frame | today's line |",
           "|---:|---|---|---|---|"]
    for m in schema.messages:
        out.append(f"| {m.kind} | `{m.name}` | {m.direction} | {m.frame} | `{m.line}` |")
    out += ["", "## Fields", ""]
    for m in schema.messages:
        out.append(f"### `{m.name}` (kind {m.kind})")
        out.append("")
        if m.note:
            out.append(m.note)
            out.append("")
        if m.fields:
            out.append("| field | type | |")
            out.append("|---|---|---|")
            for n, t, o in m.fields:
                out.append(f"| `{n}` | {t} | {'optional' if o else ''} |")
        else:
            out.append("(no fields)")
        out.append("")
    out += ["## Codecs", "",
            "- C++: `runtime/wire/wire_gen.hpp` / `wire_gen.cpp` (namespace `saguaro::wire`): one",
            "  struct per message, `encode_<name>` / `decode_<name>`, `split_frame`, `wire_error`;",
            "  the two-stage startup handshake (D-006) is `runtime/wire/handshake.hpp` / `.cpp`:",
            "  `engine_hello` / `hello_ack` / `check_engine_hello` / `check_hello_ack`,",
            "  `handshake_error`.",
            "- Python: `serve/wire/wire_gen.py` (`serve.wire`): `encode(name, obj)`,",
            "  `decode_frame(data) -> (name, dict)`, `WireError`, `PROTO`, `SCHEMA_HASH`;",
            "  the handshake is `serve/wire/handshake.py` with the same four entries, `HandshakeError`.",
            "- Tests: `serve/test_wire_codec.py` (Python round-trips),",
            "  `tools/test_wire_cpp_codec.py` (compiles and runs `runtime/wire/tests/wire_gen_test.cpp`",
            "  with the host compiler - CPU only); the handshake's pipe-pair tests are",
            "  `serve/test_wire_handshake.py` and `tools/test_wire_cpp_handshake.py`;",
            "  the fuzz target's bounded runs are `serve/test_wire_fuzz.py` and",
            "  `tools/test_wire_cpp_fuzz.py`, and the replay fixture's tests (PLAN-p5-fuzz-replay)",
            "  are `serve/test_wire_replay.py` and `tools/test_wire_cpp_replay.py` - the fixture",
            "  `wire/fixtures/replay-exchange.frames`, recorded by `tools/wire/record_replay.py`.",
            "- Fuzz: `python3 tools/wire/fuzz_decode.py --seed 1 --iterations 20000`, or the bounded",
            "  `--seconds 60` (CPU; the decoder must fail loudly or succeed - never anything else);",
            "  the C++ target is `runtime/wire/tests/wire_fuzz.cpp` - a libFuzzer entry under clang,",
            "  a standalone deterministic driver under any host compiler.",
            ""]
    return "\n".join(out).replace("__GENERATED_NOTE__", GENERATED_NOTE)


def outputs(schema: Schema) -> dict:
    hpp, cpp = gen_cpp(schema)
    py, init = gen_python(schema)
    return {
        ROOT / "runtime" / "wire" / "wire_gen.hpp": hpp,
        ROOT / "runtime" / "wire" / "wire_gen.cpp": cpp,
        ROOT / "serve" / "wire" / "__init__.py": init,
        ROOT / "serve" / "wire" / "wire_gen.py": py,
        ROOT / "docs" / "WIRE.md": gen_docs(schema),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 while any generated file is not what wire/schema.toml gives")
    a = ap.parse_args(argv)
    raw = SCHEMA.read_bytes()
    schema = Schema(tomllib.loads(raw.decode("utf-8")), raw)
    files = outputs(schema)
    stale = []
    for path, text in files.items():
        cur = path.read_text(encoding="utf-8") if path.exists() else None
        if a.check:
            if cur != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if cur != text:
                path.write_text(text, encoding="utf-8")
                print(f"wrote {path.relative_to(ROOT)}")
    if a.check:
        if stale:
            print("generated files are stale - run:  python3 tools/wire/gen.py", file=sys.stderr)
            for s in stale:
                print(f"  {s}", file=sys.stderr)
            return 1
        print(f"wire codecs are up to date with wire/schema.toml ({len(schema.messages)} messages, "
              f"{schema.hash})")
    return 0


if __name__ == "__main__":
    sys.exit(main())