# bhray: GPU ray tracer for a camera falling into a Kerr black hole

## Project conventions

- For Python, use uv: `uv sync`, `uv run`, `uv add`. Never pip install into
  this project
- Keep the README's "Running the code" section current with the exact
  commands and a prepared example
- References are cited author-year in the text, with the DOI in the list at
  the end

## C++/CUDA core (`src/bhray/csrc/`)

- "C-flavored C++": plain structs and functions, `real` for the precision,
  references, `constexpr`. No templates, class hierarchies, lambdas,
  exceptions or STL in device code
- Declarations and documentation in `.h`, definitions in `.cpp`; the entry
  files `bhray_cpu.cpp` and `bhray_cuda.cu` `#include` the `.cpp` files, so
  each backend is one translation unit (unity build)
- Derivatives are written by hand and checked against SymPy in the tests
