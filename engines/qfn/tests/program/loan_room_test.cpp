// @rule MEM-12
// tests/program/loan_room_test.cpp - a prompt pass runs only in room it was lent.
#include "saguaro_qfn/prefill/loan_room.hpp"

#include <cstdio>

static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++bad; }
}

int main() {
    strata::prefill::LoanRoom r;
    std::string e;
    check(r.may_run(true, 0, e) && e.empty(), "outside serve the region is the run's");
    r.returned();
    check(!r.may_run(true, 2, e), "serve, nothing lent yet: refused");
    check(e.find("no loan") != std::string::npos && e.find("GPU 2") != std::string::npos, "the error names the loan and the card");
    e.clear();
    check(r.may_run(false, 0, e) && e.empty(), "its own buffers need no loan");
    r.lent();
    check(r.may_run(true, 0, e) && r.may_run(true, 0, e) && e.empty(), "lent: every pass of the read runs");
    r.returned();
    check(!r.may_run(true, 0, e), "given back: refused again");
    std::printf("loan_room_test: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad != 0;
}
