@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set CMAKE_GENERATOR=Ninja
set CMAKE_ARGS=-DGGML_CUDA=ON
set FORCE_CMAKE=1
D:\ai\.venv311\Scripts\python.exe -m pip install --no-cache-dir --force-reinstall llama-cpp-python
