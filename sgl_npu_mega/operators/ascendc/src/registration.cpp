// Loading this extension runs the static registrations linked from mk_operators.
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    (void)m;
}
