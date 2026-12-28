// models/glimmer/vision/glm_proc.hpp - the vision program's child process (gl-pictures-141 step 1).
//
// The model host has no child-process precedent (the server starts the picture readers in Python - QFN's
// serve/qfn_engine.py's Vision, the shared serve/server.py's Vision), so this is the host's own minimal one,
// carrying QFN's reader protocol (engines/qfn/tools/vision/strata_vision.cpp's shape: a READY line, one
// command at a time over stdin, the answer in a file, QUIT at the end).  Invented here and named
// (ref/RULES.md): POSIX fork + execvp + two pipes; Windows CreateProcess + two anonymous pipes.  One
// program, one line in flight - the tower's encode is the only writer (the host's picture step serialises
// it); stop() closes stdin (the program's read loop ends on EOF, as strata_vision.cpp's does) and reaps.
#pragma once

#include <atomic>
#include <string>
#include <utility>
#include <vector>

namespace glimmer::vision {

using ProcEnv = std::vector<std::pair<std::string, std::string>>;   // settings a child gets beside this process's own

/// The settings that leave a child the one card this process numbers `dev`: that entry of this process's own
/// CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES list (HIP reads the first where the second is not set), else `dev`.
/// Empty for dev < 0.
ProcEnv one_card_env(int dev);

class VisionProc {
public:
    VisionProc() = default;
    ~VisionProc();
    VisionProc(const VisionProc&) = delete;
    VisionProc& operator=(const VisionProc&) = delete;

    // Start the program (args[0] is the program's path; the rest are its arguments).  False + err: it could
    // not start (the path is not a program, the fork failed).  The program's stderr is this process's.
    // `env`: set in the program only.  `without`: a variable of this process the program does not get.
    bool start(const std::vector<std::string>& args, std::string& err, const ProcEnv& env = {}, const std::string& without = {});

    // One line from the program's stdout, newline stripped.  False + err: it ended (or the read failed) -
    // the caller says so by name and starts a fresh program at the next command (QFN's restart).
    // `abandon` (nullable): set, the wait for the line ends within a moment, false.
    bool readline(std::string& line, std::string& err, const std::atomic<bool>* abandon = nullptr);

    // One line to the program's stdin, newline appended.  False + err: it ended or the write failed.
    bool writeline(const std::string& line, std::string& err);

    // Stop it: QUIT, close stdin (the program's loop ends on EOF and it cleans up), wait briefly, and kill
    // a program that lingers.  `now`: killed at once (its answer is nobody's).  Idempotent; the object is reusable
    // (start() again).
    void stop(bool now = false);

    // Whether a program is started and still running (one that ended on its own is reaped here).
    bool alive();

private:
#ifdef _WIN32
    void* h_proc_ = nullptr;   // HANDLE (the program)
    void* h_in_ = nullptr;     // HANDLE (the parent's write end: the child's stdin)
    void* h_out_ = nullptr;    // HANDLE (the parent's read end: the child's stdout)
#else
    int pid_ = -1;
    int in_fd_ = -1;    // the child's stdin (the parent writes)
    int out_fd_ = -1;   // the child's stdout (the parent reads)
#endif
    bool running_ = false;
};

}  // namespace glimmer::vision