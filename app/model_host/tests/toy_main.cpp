// app/model_host/tests/toy_main.cpp - `saguaro-model-toy`: the model host over the toy family (host memory), the
// server's CPU end-to-end test's engine (serve/test_model_host.py).
#include "../host_main.hpp"
#include "toy_family.hpp"

int main(int argc, char** argv) {
    toy::register_toy();
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_host_part_memory);
}
