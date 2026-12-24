// admit_first.hpp: PLAN resume-first-1212's queue rule - a returning turn's small read goes on its own
// (synthetic: no model, no GPU).
#include "saguaro_qfn/program/admit_first.hpp"

#include <cstdio>

using strata::program::admit_first::out_of_line;
using strata::program::admit_first::small_read;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // small_read: the 12-11 log's shape - a returning turn of 96802 tokens the engine holds 96757 of
    CHECK(small_read(96802, 96757, 96));                       // 44 new tokens: fast-lane sized
    CHECK(small_read(96802, 96706, 96));                       // 95 new tokens: under the cap
    CHECK(small_read(96802, 96705, 96));                       // 96 new tokens: at the cap itself
    CHECK(!small_read(96802, 96704, 96));                      // 97 new tokens: one past the cap
    CHECK(!small_read(382744, 0, 96));                         // a fresh full read: nothing held, 382743 new
    CHECK(!small_read(382744, 191371, 96));                    // a full read at half: 191372 new - not small
    // the edges
    CHECK(small_read(2, 1, 96));                               // one new token after the held start
    CHECK(!small_read(2, 2, 96));                              // held at the last token: no start
    CHECK(!small_read(2, 3, 96));                              // held past the prompt: no start
    CHECK(!small_read(40, -1, 96));                            // a negative held: no start
    CHECK(!small_read(40, 0, 0));                              // the fast lane off: no small read
    CHECK(!small_read(40, 0, -96));                            // (a negative cap: none)
    CHECK(!small_read(0, 0, 96));                              // an empty prompt
    CHECK(small_read(1, 0, 96));                               // a one-token prompt: its only token is the lane's
    CHECK(small_read(97, 0, 96));                              // exactly the fast lane's 96 read tokens
    CHECK(!small_read(98, 0, 96));                             // one past it
    // out_of_line: the head must be a line the run cannot take, and the read small
    CHECK(out_of_line(true, true));
    CHECK(!out_of_line(false, true));                          // the head is consumable: the line goes in order
    CHECK(!out_of_line(true, false));                          // a long admission waits for its round as before
    CHECK(!out_of_line(false, false));
    if (fails == 0) std::printf("admit_first_test: ok\n");
    return fails == 0 ? 0 : 1;
}