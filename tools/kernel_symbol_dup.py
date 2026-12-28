#!/usr/bin/env python3
"""kernel_symbol_dup.py - fail when libraries that one program links define the same name in two ways.

The linker says nothing about either kind:
  strong   an archive member is pulled only for an undefined symbol, so the first archive wins.
  weak     templates, inline functions, the host stubs of kernel templates: all copies are merged into one.  Right for
           one source compiled twice, wrong for two versions of it.

Usage: kernel_symbol_dup.py LIB1 LIB2 [LIB3 ...]          any strong name in two libraries
       kernel_symbol_dup.py --program BUILD_DIR TARGET    every library on TARGET's link line (a Ninja build)

--program fails on a strong name that comes from two different sources, or from one source built with other defines into
other code, and on a weak name outside our own namespaces and std whose copies differ (borrowed code in two versions).
One source built into two libraries alike is listed, not failed.  Exit 1 on a clash, 0 without, 2 on a usage / tool
error.
"""
import collections
import hashlib
import os
import re
import struct
import subprocess
import sys

STRONG, WEAK = 1, 2
OURS = re.compile(r"^(?:[\w:&*<> ]+ )?(?:std|__gnu_cxx|strata\w*|saguaro|maya|nemochonk|glimmer)::")


def die(why):
    print(f"kernel_symbol_dup: {why}", file=sys.stderr)
    sys.exit(2)


def members(path):
    """(object name, bytes) of every member of an ar archive."""
    with open(path, "rb") as f:
        d = f.read()
    if d[:8] != b"!<arch>\n":
        die(f"{path} is not an archive")
    o, names = 8, b""
    while o + 60 <= len(d):
        name, size = d[o:o + 16].rstrip(), int(d[o + 48:o + 58])
        body = d[o + 60:o + 60 + size]
        o += 60 + size + (size & 1)
        if name == b"//":
            names = body
        elif name not in (b"/", b"/SYM64/"):
            if name[:1] == b"/":
                k = int(name[1:])
                name = names[k:names.index(b"\n", k)]
            yield name.rstrip(b"/").decode(), body


def symbols(b):
    """(name, bind, digest of its bytes) of every global definition in a 64-bit little-endian ELF object."""
    if b[:6] != b"\x7fELF\x02\x01":
        return
    at, = struct.unpack_from("<Q", b, 40)
    size, count = struct.unpack_from("<HH", b, 58)
    count = count or struct.unpack_from("<Q", b, at + 32)[0]
    sec = [struct.unpack_from("<IIQQQQIIQQ", b, at + i * size) for i in range(count)]
    for s in sec:
        if s[1] != 2:      # SHT_SYMTAB
            continue
        text = sec[s[6]][4]
        for k in range(s[5] // 24):
            name, info, _, index, value, length = struct.unpack_from("<IBBHQQ", b, s[4] + 24 * k)
            if index == 0 or index >= 0xff00 or info >> 4 not in (STRONG, WEAK) or info & 15 > 2:
                continue
            home = sec[index]
            code = b"" if home[1] == 8 else b[home[4] + value:home[4] + value + length]
            yield (b[text + name:b.index(b"\0", text + name)].decode(), info >> 4,
                   hashlib.md5(code + length.to_bytes(8, "little")).hexdigest())


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True)
        return out.stdout.split("\n") if out.returncode == 0 else names
    except OSError:
        return names


def program(build, target):
    """The archives on the target's link line, and for each (archive, member) its (source, defines)."""
    ninja = os.path.join(build, "build.ninja")
    if not os.path.isfile(ninja):
        die(f"{build} is not a Ninja build")
    with open(ninja) as f:
        text = f.read().replace("$\n", "")
    libs, of, objects = [], collections.defaultdict(list), {}
    for block in text.split("\n\n"):
        lines = [x for x in block.split("\n") if x and x[0] != "#"]
        if not lines or not lines[0].startswith("build "):
            continue
        outs, _, ins = lines[0][6:].partition(": ")
        outs, ins = outs.split(" | ")[0].split(), re.split(r" \|\|? ", ins)[0].split()[1:]
        keys = dict(x.lstrip().split(" = ", 1) for x in lines[1:] if " = " in x)
        for out in outs:
            if out == target and "LINK_LIBRARIES" in keys:
                libs = list(dict.fromkeys(x for x in keys["LINK_LIBRARIES"].split() if x.endswith(".a")))
            elif out.endswith(".a"):
                of[out] += [x for x in ins if x.endswith(".o")]
            elif out.endswith(".o") and ins:
                objects[out] = (os.path.normpath(ins[0]), " ".join(sorted(set(keys.get("DEFINES", "").split()))))
    if not libs:
        die(f"no target {target} with libraries in {ninja}")
    made = {}
    for lib in libs:
        for obj in of[lib]:
            made.setdefault((lib, os.path.basename(obj)), objects.get(obj, (obj, "")))
    return libs, made


def main(argv):
    whole = argv[1:2] == ["--program"]
    if len(argv) != 4 if whole else len(argv) < 3:
        die("usage: kernel_symbol_dup.py LIB1 LIB2 [LIB3 ...] | --program BUILD_DIR TARGET")
    libs, made = program(argv[2], argv[3]) if whole else (argv[1:], {})
    seen = collections.defaultdict(list)     # name -> [(library, member, bind, digest)]
    for lib in libs:
        path = os.path.join(argv[2], lib) if whole else lib
        if not os.path.isfile(path):
            die(f"{path} is not built")
        for member, body in members(path):
            for name, bind, digest in symbols(body):
                seen[name].append((lib, member, bind, digest))
    clash, twice, inlined = [], collections.Counter(), 0
    shared = [(n, v) for n, v in seen.items() if len({x[0] for x in v}) > 1]
    for (_, v), plain in zip(shared, demangle([n for n, _ in shared])):
        strong = [x for x in v if x[2] == STRONG]
        src = lambda x: made.get(x[:2], (f"{x[0]}({x[1]})", ""))
        if len({x[0] for x in strong}) > 1:
            if whole and len({src(x)[0] for x in strong}) == 1 and (len({src(x) for x in strong}) == 1
                                                                    or len({x[3] for x in strong}) == 1):
                twice[src(strong[0])[0], tuple(sorted({x[0] for x in strong}))] += 1
            else:
                clash.append(("strong", plain, strong))
        elif whole and len({x[3] for x in v}) > 1:
            if OURS.match(plain):
                inlined += 1     # (one header; the compiler inlined it in different ways)
            else:
                clash.append(("strong over weak" if strong else "weak", plain, v))
    for (source, where), n in sorted(twice.items()):
        print(f"kernel_symbol_dup: built twice alike: {source}: {n} names in {' and '.join(where)}")
    if inlined:
        print(f"kernel_symbol_dup: {inlined} inline functions of our own headers and the C++ library were compiled in more than one way")
    if not clash:
        print(f"kernel_symbol_dup: no name defined in two ways by {len(libs)} libraries")
        return 0
    print(f"kernel_symbol_dup: {len(clash)} name(s) defined in more than one way:")
    for kind, plain, v in clash:
        print(f"  {plain}  ({kind})")
        for a in dict.fromkeys((x[0], *made.get(x[:2], (x[1], ""))) for x in v):
            print(f"      {a[0]}: {a[1]}")
        defs = {made.get(x[:2], ("", ""))[1] for x in v}
        if len(defs) > 1 and len({made.get(x[:2], (x[1],))[0] for x in v}) == 1:
            both = set.intersection(*(set(d.split()) for d in defs))
            print("      other defines: " + " | ".join(" ".join(sorted(set(d.split()) - both)) or "-" for d in sorted(defs)))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
