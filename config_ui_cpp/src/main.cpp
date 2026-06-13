#include <windows.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

enum class FieldType {
    Text,
    Bool,
    Combo,
};

struct FieldSpec {
    const char* key;
    const wchar_t* label;
    FieldType type;
    const char* default_value;
};

struct AppState {
    std::wstring settings_path;
    std::vector<FieldSpec> fields;
    std::unordered_map<std::string, HWND> controls;
    HWND status = nullptr;
    HFONT font = nullptr;
};

AppState g_app;

constexpr int IDC_SAVE = 100;
constexpr int IDC_RELOAD = 101;
constexpr int IDC_STATUS = 102;
constexpr int IDC_FIELD_BASE = 1000;

std::string Trim(std::string value) {
    auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), [&](unsigned char c) { return !is_space(c); }));
    value.erase(std::find_if(value.rbegin(), value.rend(), [&](unsigned char c) { return !is_space(c); }).base(), value.end());
    return value;
}

std::wstring Utf8ToWide(const std::string& text) {
    if (text.empty()) {
        return L"";
    }

    const int required = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), nullptr, 0);
    if (required <= 0) {
        return L"";
    }

    std::wstring result(required, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), result.data(), required);
    return result;
}

std::string WideToUtf8(const std::wstring& text) {
    if (text.empty()) {
        return "";
    }

    const int required = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
    if (required <= 0) {
        return "";
    }

    std::string result(required, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()), result.data(), required, nullptr, nullptr);
    return result;
}

std::wstring GetWindowTextString(HWND control) {
    const int length = GetWindowTextLengthW(control);
    std::wstring value(length + 1, L'\0');
    if (length > 0) {
        GetWindowTextW(control, value.data(), length + 1);
    }
    value.resize(length);
    return value;
}

bool ParseBool(const std::string& value, bool default_value) {
    std::string lowered = Trim(value);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (lowered == "1" || lowered == "true" || lowered == "yes" || lowered == "on") {
        return true;
    }
    if (lowered == "0" || lowered == "false" || lowered == "no" || lowered == "off") {
        return false;
    }
    return default_value;
}

bool IsInteger(const std::string& value) {
    const std::string trimmed = Trim(value);
    if (trimmed.empty()) {
        return false;
    }

    size_t position = 0;
    try {
        std::stoll(trimmed, &position);
    } catch (...) {
        return false;
    }
    return position == trimmed.size();
}

bool IsFloat(const std::string& value) {
    const std::string trimmed = Trim(value);
    if (trimmed.empty()) {
        return false;
    }

    size_t position = 0;
    try {
        std::stod(trimmed, &position);
    } catch (...) {
        return false;
    }
    return position == trimmed.size();
}

std::unordered_map<std::string, std::string> ReadEnvFile(const std::wstring& path) {
    std::unordered_map<std::string, std::string> values;

    std::ifstream input(std::filesystem::path(path), std::ios::binary);
    if (!input) {
        return values;
    }

    std::string data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (data.size() >= 3 &&
        static_cast<unsigned char>(data[0]) == 0xEF &&
        static_cast<unsigned char>(data[1]) == 0xBB &&
        static_cast<unsigned char>(data[2]) == 0xBF) {
        data.erase(0, 3);
    }

    std::istringstream stream(data);
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        line = Trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }

        const size_t separator = line.find('=');
        if (separator == std::string::npos) {
            continue;
        }

        const std::string key = Trim(line.substr(0, separator));
        const std::string value = Trim(line.substr(separator + 1));
        if (!key.empty()) {
            values[key] = value;
        }
    }

    return values;
}

bool WriteEnvFile(const std::wstring& path, const std::vector<std::pair<std::string, std::string>>& values) {
    try {
        const std::filesystem::path target(path);
        if (target.has_parent_path()) {
            std::filesystem::create_directories(target.parent_path());
        }
    } catch (...) {
        return false;
    }

    std::ofstream output(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }

    output << "# Saved by config_ui_cpp\n";
    output << "# key=value\n\n";

    for (const auto& [key, value] : values) {
        output << key << "=" << value << "\n";
    }

    return output.good();
}

std::vector<FieldSpec> BuildFields() {
    return {
        {"API_ID", L"API_ID", FieldType::Text, "0"},
        {"API_HASH", L"API_HASH", FieldType::Text, ""},
        {"PHONE", L"PHONE", FieldType::Text, ""},
        {"SESSION_NAME", L"SESSION_NAME", FieldType::Text, "ai_session"},
        {"LOG_CHANNEL", L"LOG_CHANNEL", FieldType::Text, ""},
        {"REPLY_IN_PRIVATE", L"REPLY_IN_PRIVATE", FieldType::Bool, "true"},
        {"REPLY_IN_GROUPS", L"REPLY_IN_GROUPS", FieldType::Bool, "false"},
        {"REPLY_DELAY_MIN", L"REPLY_DELAY_MIN", FieldType::Text, "10"},
        {"REPLY_DELAY_MAX", L"REPLY_DELAY_MAX", FieldType::Text, "50"},
        {"HISTORY_FILE", L"HISTORY_FILE", FieldType::Text, "chat_history.txt"},
        {"MODEL_PATH", L"MODEL_PATH", FieldType::Text, "model.pt"},
        {"TRAIN_EPOCHS", L"TRAIN_EPOCHS", FieldType::Text, "1000"},
        {"ONLINE_LEARN", L"ONLINE_LEARN", FieldType::Bool, "true"},
        {"ONLINE_EVERY", L"ONLINE_EVERY", FieldType::Text, "25"},

        {"MODEL_BACKEND", L"MODEL_BACKEND", FieldType::Combo, "auto"},
        {"GGUF_MODEL_PATH", L"GGUF_MODEL_PATH", FieldType::Text, ""},
        {"ENABLE_TURBOQUANT", L"ENABLE_TURBOQUANT", FieldType::Bool, "true"},
        {"D_MODEL", L"D_MODEL", FieldType::Text, "512"},
        {"N_HEADS", L"N_HEADS", FieldType::Text, "8"},
        {"N_LAYERS", L"N_LAYERS", FieldType::Text, "8"},
        {"D_FF", L"D_FF", FieldType::Text, "1024"},
        {"MAX_SEQ_LEN", L"MAX_SEQ_LEN", FieldType::Text, "512"},
        {"DROPOUT", L"DROPOUT", FieldType::Text, "0.1"},
        {"MAX_NEW_TOKENS", L"MAX_NEW_TOKENS", FieldType::Text, "800"},
        {"TEMPERATURE", L"TEMPERATURE", FieldType::Text, "0.9"},
        {"TOP_K", L"TOP_K", FieldType::Text, "50"},
        {"TOP_P", L"TOP_P", FieldType::Text, "0.92"},
        {"LOG_INTERVAL_MINUTES", L"LOG_INTERVAL_MINUTES", FieldType::Text, "1"},
    };
}

std::filesystem::path FindProjectRoot(std::filesystem::path start) {
    start = std::filesystem::absolute(start);
    for (int i = 0; i < 10; ++i) {
        if (std::filesystem::exists(start / "config.py")) {
            return start;
        }

        const std::filesystem::path parent = start.parent_path();
        if (parent == start) {
            break;
        }
        start = parent;
    }

    return {};
}

std::wstring ResolveSettingsPath() {
    wchar_t module_path[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, module_path, MAX_PATH);

    const std::filesystem::path exe_dir = std::filesystem::path(module_path).parent_path();

    std::filesystem::path root = FindProjectRoot(std::filesystem::current_path());
    if (root.empty()) {
        root = FindProjectRoot(exe_dir);
    }

    if (!root.empty()) {
        return (root / "config_ui_cpp" / "settings.env").wstring();
    }

    return (exe_dir / "settings.env").wstring();
}

void SetStatus(const std::wstring& text) {
    if (g_app.status != nullptr) {
        SetWindowTextW(g_app.status, text.c_str());
    }
}

HWND CreateControl(
    DWORD ex_style,
    LPCWSTR class_name,
    LPCWSTR text,
    DWORD style,
    int x,
    int y,
    int width,
    int height,
    HWND parent,
    int id) {
    HWND control = CreateWindowExW(
        ex_style,
        class_name,
        text,
        WS_CHILD | WS_VISIBLE | style,
        x,
        y,
        width,
        height,
        parent,
        reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
        GetModuleHandleW(nullptr),
        nullptr);

    if (control != nullptr && g_app.font != nullptr) {
        SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.font), TRUE);
    }

    return control;
}

void SetFieldValue(const FieldSpec& field, const std::string& value) {
    auto it = g_app.controls.find(field.key);
    if (it == g_app.controls.end() || it->second == nullptr) {
        return;
    }

    HWND control = it->second;
    if (field.type == FieldType::Bool) {
        const bool checked = ParseBool(value, ParseBool(field.default_value, false));
        SendMessageW(control, BM_SETCHECK, checked ? BST_CHECKED : BST_UNCHECKED, 0);
        return;
    }

    if (field.type == FieldType::Combo) {
        const std::wstring as_wide = Utf8ToWide(value.empty() ? field.default_value : value);
        int index = static_cast<int>(SendMessageW(control, CB_FINDSTRINGEXACT, static_cast<WPARAM>(-1), reinterpret_cast<LPARAM>(as_wide.c_str())));
        if (index == CB_ERR) {
            index = 0;
        }
        SendMessageW(control, CB_SETCURSEL, static_cast<WPARAM>(index), 0);
        return;
    }

    const std::wstring as_wide = Utf8ToWide(value);
    SetWindowTextW(control, as_wide.c_str());
}

std::string ReadFieldValue(const FieldSpec& field) {
    auto it = g_app.controls.find(field.key);
    if (it == g_app.controls.end() || it->second == nullptr) {
        return "";
    }

    HWND control = it->second;

    if (field.type == FieldType::Bool) {
        const bool checked = SendMessageW(control, BM_GETCHECK, 0, 0) == BST_CHECKED;
        return checked ? "true" : "false";
    }

    if (field.type == FieldType::Combo) {
        const int index = static_cast<int>(SendMessageW(control, CB_GETCURSEL, 0, 0));
        if (index == CB_ERR) {
            return field.default_value;
        }

        wchar_t buffer[64] = {};
        SendMessageW(control, CB_GETLBTEXT, static_cast<WPARAM>(index), reinterpret_cast<LPARAM>(buffer));
        return Trim(WideToUtf8(buffer));
    }

    return Trim(WideToUtf8(GetWindowTextString(control)));
}

void LoadSettingsIntoUi() {
    const auto values = ReadEnvFile(g_app.settings_path);

    for (const auto& field : g_app.fields) {
        auto it = values.find(field.key);
        if (it != values.end()) {
            SetFieldValue(field, it->second);
        } else {
            SetFieldValue(field, field.default_value);
        }
    }

    SetStatus(L"Loaded settings from " + g_app.settings_path);
}

bool SaveSettingsFromUi() {
    std::unordered_map<std::string, std::string> values;
    for (const auto& field : g_app.fields) {
        values[field.key] = ReadFieldValue(field);
    }

    const std::unordered_set<std::string> integer_keys = {
        "API_ID", "REPLY_DELAY_MIN", "REPLY_DELAY_MAX", "TRAIN_EPOCHS", "ONLINE_EVERY",
        "D_MODEL", "N_HEADS", "N_LAYERS", "D_FF", "MAX_SEQ_LEN", "MAX_NEW_TOKENS",
        "TOP_K", "LOG_INTERVAL_MINUTES"
    };

    const std::unordered_set<std::string> float_keys = {
        "DROPOUT", "TEMPERATURE", "TOP_P"
    };

    for (const auto& key : integer_keys) {
        if (!IsInteger(values[key])) {
            MessageBoxW(nullptr, Utf8ToWide("Invalid integer: " + key).c_str(), L"Validation error", MB_ICONERROR | MB_OK);
            return false;
        }
    }

    for (const auto& key : float_keys) {
        if (!IsFloat(values[key])) {
            MessageBoxW(nullptr, Utf8ToWide("Invalid number: " + key).c_str(), L"Validation error", MB_ICONERROR | MB_OK);
            return false;
        }
    }

    int delay_min = std::stoi(values["REPLY_DELAY_MIN"]);
    int delay_max = std::stoi(values["REPLY_DELAY_MAX"]);
    if (delay_min > delay_max) {
        std::swap(delay_min, delay_max);
        values["REPLY_DELAY_MIN"] = std::to_string(delay_min);
        values["REPLY_DELAY_MAX"] = std::to_string(delay_max);
    }

    std::vector<std::pair<std::string, std::string>> ordered;
    ordered.reserve(g_app.fields.size());
    for (const auto& field : g_app.fields) {
        ordered.emplace_back(field.key, values[field.key]);
    }

    if (!WriteEnvFile(g_app.settings_path, ordered)) {
        MessageBoxW(nullptr, L"Cannot write settings.env", L"Save error", MB_ICONERROR | MB_OK);
        return false;
    }

    SetStatus(L"Saved settings to " + g_app.settings_path);
    return true;
}

void CreateUi(HWND window) {
    g_app.font = static_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));

    const int left_count = 14;
    const int start_y = 20;
    const int row_height = 30;
    const int left_x = 20;
    const int right_x = 470;
    const int label_width = 170;
    const int input_width = 250;
    const int input_height = 23;

    for (size_t i = 0; i < g_app.fields.size(); ++i) {
        const FieldSpec& field = g_app.fields[i];
        const int column = static_cast<int>(i) < left_count ? 0 : 1;
        const int row = column == 0 ? static_cast<int>(i) : static_cast<int>(i) - left_count;
        const int x = column == 0 ? left_x : right_x;
        const int y = start_y + row * row_height;

        const int control_id = IDC_FIELD_BASE + static_cast<int>(i);

        if (field.type == FieldType::Bool) {
            HWND checkbox = CreateControl(
                0,
                L"BUTTON",
                field.label,
                BS_AUTOCHECKBOX | WS_TABSTOP,
                x + label_width,
                y,
                input_width,
                input_height,
                window,
                control_id);
            g_app.controls[field.key] = checkbox;
            continue;
        }

        CreateControl(
            0,
            L"STATIC",
            field.label,
            0,
            x,
            y + 3,
            label_width,
            input_height,
            window,
            control_id + 5000);

        if (field.type == FieldType::Combo) {
            HWND combo = CreateControl(
                0,
                L"COMBOBOX",
                L"",
                CBS_DROPDOWNLIST | WS_TABSTOP | WS_VSCROLL,
                x + label_width,
                y,
                input_width,
                200,
                window,
                control_id);

            SendMessageW(combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"auto"));
            SendMessageW(combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"gguf"));
            SendMessageW(combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"minigpt"));
            g_app.controls[field.key] = combo;
            continue;
        }

        HWND edit = CreateControl(
            WS_EX_CLIENTEDGE,
            L"EDIT",
            L"",
            ES_AUTOHSCROLL | WS_TABSTOP,
            x + label_width,
            y,
            input_width,
            input_height,
            window,
            control_id);

        g_app.controls[field.key] = edit;
    }

    CreateControl(0, L"BUTTON", L"Save", WS_TABSTOP, 20, 500, 130, 30, window, IDC_SAVE);
    CreateControl(0, L"BUTTON", L"Reload", WS_TABSTOP, 160, 500, 130, 30, window, IDC_RELOAD);

    g_app.status = CreateControl(0, L"STATIC", L"", 0, 20, 540, 860, 30, window, IDC_STATUS);

    LoadSettingsIntoUi();
}

LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM w_param, LPARAM l_param) {
    switch (message) {
    case WM_CREATE:
        CreateUi(window);
        return 0;

    case WM_COMMAND: {
        const int command_id = LOWORD(w_param);
        if (command_id == IDC_SAVE) {
            SaveSettingsFromUi();
            return 0;
        }
        if (command_id == IDC_RELOAD) {
            LoadSettingsIntoUi();
            return 0;
        }
        break;
    }

    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;

    default:
        break;
    }

    return DefWindowProcW(window, message, w_param, l_param);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show_command) {
    g_app.fields = BuildFields();
    g_app.settings_path = ResolveSettingsPath();

    WNDCLASSEXW window_class = {};
    window_class.cbSize = sizeof(WNDCLASSEXW);
    window_class.lpfnWndProc = WindowProc;
    window_class.hInstance = instance;
    window_class.lpszClassName = L"ConfigUiCppWindow";
    window_class.hCursor = LoadCursor(nullptr, IDC_ARROW);
    window_class.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);

    if (!RegisterClassExW(&window_class)) {
        return 1;
    }

    HWND window = CreateWindowExW(
        0,
        window_class.lpszClassName,
        L"Project Settings (C++)",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        930,
        620,
        nullptr,
        nullptr,
        instance,
        nullptr);

    if (window == nullptr) {
        return 1;
    }

    ShowWindow(window, show_command);
    UpdateWindow(window);

    MSG msg = {};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    return 0;
}
