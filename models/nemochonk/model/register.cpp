// models/nemochonk/model/register.cpp - the family's registry entry (ARCH 3: register_family(name, describe,
// factory)): the explicit register_nemochonk() call, the Glimmer Model's pattern (a static library's
// self-registering object is dropped by the linker unless something references it).
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/model/nc_spec.hpp"

namespace nemochonk::model {

void register_nemochonk() { sm::register_family(kFamily, &describe_config, &make_model); }

}  // namespace nemochonk::model
