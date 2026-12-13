BUILD_EXAMPLES=OFF
BUILD_PYTHON=OFF
BUILD_TYPE=Release
CMAKE_ARGS:=$(CMAKE_ARGS)

default:
	@mkdir -p build
	@cd build && cmake .. -DBUILD_EXAMPLES=$(BUILD_EXAMPLES) -DBUILD_PYTHON=$(BUILD_PYTHON) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) $(CMAKE_ARGS) && make

debug:
	@make default BUILD_TYPE=Debug

apps:
	@make default BUILD_EXAMPLES=ON

debug_apps:
	@make debug BUILD_EXAMPLES=ON

# fork: the apps and the Python module, for the interpreter on PATH; phony, as python/ holds its source
.PHONY: python
python:
	@make apps BUILD_PYTHON=ON CMAKE_ARGS=-DPython_EXECUTABLE=$(shell command -v python)

clean:
	@rm -rf build*
