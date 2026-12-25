// models/glimmer/vision/tower.hpp - the vision process side's stub interface (GL1.5).
//
// ARCH 3's seat.  include/saguaro/model/model.hpp (the model-family plug-in interface, GL1.1 step 1)
// forward declares `namespace saguaro::model::vision { class Tower; }` and Model::tower() returns a
// Tower*.  GL1.5 wrote the definition here, on the VISION PROCESS side only ("define it in the vision
// process side only", so the Model side stayed untouched and GL1.1 could call through it when its Model
// landed).  host-pictures-141 step 1 moves the definition into the seat itself - the host's picture step
// (runtime/sched's HostLoop) calls the tower over every family, so it cannot name one - and this header
// is that definition's home for the family: it includes the seat and adds nothing.  The interface is
// byte-for-byte GL1.5's (peak_bytes / tokens_per_picture / encode / on_gpu, the same comments).
//
// Glimmer's tower is EXTERNAL (D-012; ref/ARCH-saguaro.md 9: external towers stay through 1.4 behind one
// picture interface and the loan of 5.8).  The process is llama.cpp's mtmd at the pin setup.py names
// (LLAMA_CPP_COMMIT, which carries PROJECTOR_TYPE_MUSE_GLIMMER and mtmd_image_preprocessor_muse_glimmer),
// so the seat is deliberately small and stable - a picture blob in, an embeddings file out - and everything
// Glimmer-specific (the limits, the loan, the per-encode place, the tower's own host-side preparation)
// lives beside it in glm_vision.hpp.  Nothing here allocates, opens a device or reads a file.
#pragma once

#include "saguaro/model/model.hpp"