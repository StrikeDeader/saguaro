# models/ - the model families' declarations (ARCH-saguaro 0: "models/<family>/ implement it").
#
# Today only models/fake lives here (PLAN-p1-gpu-fake item 2): the fake model the saguaro-fake engine stand-in
# answers with, so the server tests run with no GPU.  The real families stay in the engine trees
# (engines/qfn, src/ds4, ...) until the runtime split lands (P4/P7); ARCH's models/<family>/register.cpp shape is
# what a family grows into when its port lands.
