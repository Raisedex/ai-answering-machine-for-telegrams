# C++ Visual Config UI

Standalone Windows GUI for editing project settings. The app writes values to `settings.env` in this folder.

## Build (Windows)

```powershell
cd config_ui_cpp
cmake -S . -B build
cmake --build build --config Release
```

## Run

```powershell
.\build\Release\config_ui.exe
```

After saving in GUI, Python modules read `config_ui_cpp/settings.env` automatically via `config.py`.
