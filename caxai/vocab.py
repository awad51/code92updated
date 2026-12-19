"""Vocabularies for the synthetic malware world.

Everything a sample is made of lives here: opcode tokens, the 300 frequency
ranked API calls, malware families and the *causal* motifs that make a
program belong to a family.  Because the generator knows which features are
causal, the pipeline's causal-alignment claims can be checked against ground
truth, which is impossible on real data.
"""

FAMILIES = ["benign", "trojan", "ransomware", "spyware", "loader"]
NUM_CLASSES = len(FAMILIES)
PLATFORMS = ["pe", "android"]

# --------------------------------------------------------------------------
# Opcodes (x86-like for PE files, Dalvik-like for Android apps)
# --------------------------------------------------------------------------
PE_OPCODES = [
    "mov", "push", "pop", "lea", "add", "sub", "inc", "dec", "cmp", "test",
    "jmp", "je", "jne", "jg", "jl", "call", "ret", "and", "or", "xor", "not",
    "shl", "shr", "rol", "ror", "imul", "idiv", "movzx", "movsx", "cdq",
    "xchg", "pxor", "aesenc", "aesenclast", "pshufb", "rdtsc", "cpuid", "int3",
    "syscall", "stosb", "lodsb", "rep_movsb", "loop", "leave", "enter",
]
DALVIK_OPCODES = [
    "invoke-virtual", "invoke-static", "invoke-direct", "const-string", "const",
    "move-result", "move-result-object", "iget", "iput", "sget", "sput",
    "new-instance", "new-array", "aget", "aput", "if-eqz", "if-nez", "goto",
    "return-void", "return-object", "check-cast", "add-int", "xor-int",
    "shl-int", "array-length", "fill-array-data", "monitor-enter", "throw",
]
OPCODES = ["<pad>", "nop"] + PE_OPCODES + DALVIK_OPCODES
OP2ID = {o: i for i, o in enumerate(OPCODES)}
PAD_ID, NOP_ID = 0, 1
VOCAB_SIZE = len(OPCODES)

# common opcode frequencies (unnormalised) used as background "program noise"
PE_BACKGROUND = {
    "mov": 30, "push": 14, "pop": 10, "lea": 8, "add": 8, "sub": 6, "inc": 3,
    "dec": 3, "cmp": 9, "test": 7, "jmp": 6, "je": 6, "jne": 6, "jg": 2,
    "jl": 2, "call": 10, "ret": 4, "and": 3, "or": 3, "xor": 4, "not": 1,
    "shl": 1.5, "shr": 1.5, "rol": .4, "ror": .4, "imul": 1, "idiv": .5,
    "movzx": 3, "movsx": 1, "cdq": .5, "xchg": .3, "pxor": .3, "aesenc": .05,
    "aesenclast": .05, "pshufb": .1, "rdtsc": .05, "cpuid": .05, "int3": .3,
    "syscall": .1, "stosb": .3, "lodsb": .3, "rep_movsb": .3, "loop": .2,
    "leave": 2, "enter": .2, "nop": 2,
}
DALVIK_BACKGROUND = {
    "invoke-virtual": 25, "invoke-static": 10, "invoke-direct": 8,
    "const-string": 8, "const": 10, "move-result": 8, "move-result-object": 9,
    "iget": 10, "iput": 7, "sget": 4, "sput": 2, "new-instance": 5,
    "new-array": 1, "aget": 2, "aput": 1.5, "if-eqz": 6, "if-nez": 6,
    "goto": 4, "return-void": 5, "return-object": 4, "check-cast": 3,
    "add-int": 3, "xor-int": .3, "shl-int": .3, "array-length": 1.5,
    "fill-array-data": .2, "monitor-enter": .5, "throw": .5, "nop": 1,
}

# n-gram motifs that *cause* membership of a family (per platform)
MOTIFS = {
    "pe": {
        "benign": [["push", "mov", "call", "add", "ret"],
                   ["cmp", "jne", "mov", "inc", "jmp"],
                   ["lea", "push", "call", "test", "je"]],
        "trojan": [["push", "push", "push", "call", "xchg", "test"],
                   ["call", "pop", "sub", "mov", "jmp"],
                   ["mov", "int3", "cmp", "jne", "call"]],
        "ransomware": [["xor", "rol", "aesenc", "aesenc", "aesenclast", "loop"],
                       ["pxor", "pshufb", "xor", "dec", "jne"],
                       ["rep_movsb", "call", "test", "jne", "xor"]],
        "spyware": [["rdtsc", "cpuid", "cmp", "jl"],
                    ["call", "mov", "shl", "or", "call"],
                    ["lodsb", "xor", "stosb", "loop"]],
        "loader": [["call", "pop", "lea", "call", "jmp"],
                   ["mov", "add", "movzx", "cmp", "jne", "call"],
                   ["push", "ret", "xchg", "jmp"]],
    },
    "android": {
        "benign": [["invoke-virtual", "move-result", "if-eqz", "return-void"],
                   ["new-instance", "invoke-direct", "iput", "return-object"]],
        "trojan": [["const-string", "invoke-static", "move-result-object", "invoke-virtual", "goto"],
                   ["sget", "invoke-virtual", "move-result-object", "throw"]],
        "ransomware": [["aget", "xor-int", "aput", "add-int", "if-nez"],
                       ["new-array", "fill-array-data", "invoke-static", "xor-int"]],
        "spyware": [["invoke-virtual", "move-result-object", "const-string", "invoke-virtual", "sput"],
                    ["monitor-enter", "iget", "invoke-static", "sput"]],
        "loader": [["new-instance", "const-string", "invoke-direct", "check-cast", "invoke-virtual", "move-result-object"],
                   ["const-string", "invoke-static", "check-cast", "invoke-virtual"]],
    },
}

# semantically equivalent substitutions used by polymorphic engines
SUBSTITUTIONS = {
    "xor": [["pxor"], ["not", "and"]],
    "pxor": [["xor"]],
    "add": [["lea"], ["sub", "not"]],
    "inc": [["add"]],
    "dec": [["sub"]],
    "mov": [["push", "pop"], ["lea"]],
    "jmp": [["push", "ret"]],
    "call": [["push", "jmp"]],
    "loop": [["dec", "jne"]],
    "rol": [["shl", "or"]],
    "aesenc": [["pxor", "pshufb"]],
    "test": [["cmp"]],
    "xor-int": [["add-int", "shl-int"]],
    "invoke-virtual": [["invoke-direct"]],
    "goto": [["if-eqz"]],
    "const-string": [["sget"]],
}

# dead code: tokens with no semantic effect
DEAD_CODE = {"pe": ["nop", "xchg", "mov", "lea"], "android": ["nop", "const", "goto"]}

# --------------------------------------------------------------------------
# API calls (top-300 frequency ranked list)
# --------------------------------------------------------------------------
CAUSAL_APIS = {
    "pe": {
        "trojan": ["CreateRemoteThread", "WriteProcessMemory", "VirtualAllocEx",
                   "OpenProcess", "InternetOpenUrlA", "RegSetValueExA"],
        "ransomware": ["CryptEncrypt", "CryptGenKey", "CryptAcquireContextW",
                       "FindFirstFileW", "FindNextFileW", "MoveFileExW",
                       "DeleteShadowCopies"],
        "spyware": ["GetAsyncKeyState", "SetWindowsHookExA", "GetClipboardData",
                    "BitBlt", "GetForegroundWindow", "HttpSendRequestA"],
        "loader": ["URLDownloadToFileA", "LoadLibraryA", "GetProcAddress",
                   "VirtualProtect", "CreateProcessA", "WinExec"],
    },
    "android": {
        "trojan": ["Runtime.exec", "TelephonyManager.getDeviceId",
                   "URL.openConnection", "BroadcastReceiver.abortBroadcast"],
        "ransomware": ["Cipher.doFinal", "DevicePolicyManager.lockNow",
                       "File.delete", "File.listFiles", "SecretKeySpec.init"],
        "spyware": ["LocationManager.getLastKnownLocation", "SmsManager.sendTextMessage",
                    "PackageManager.getInstalledPackages", "AudioRecord.startRecording",
                    "ContentResolver.queryContacts"],
        "loader": ["DexClassLoader.loadClass", "PackageInstaller.install",
                   "Class.forName", "Method.invoke"],
    },
}
BENIGN_APIS = {
    "pe": ["CreateFileW", "ReadFile", "WriteFile", "CloseHandle", "GetModuleHandleW",
           "HeapAlloc", "HeapFree", "MessageBoxW", "GetSystemTime", "Sleep",
           "RegOpenKeyExW", "RegQueryValueExW", "RegCloseKey", "GetLastError",
           "SetLastError", "GetCommandLineW", "ExitProcess", "GetStartupInfoW",
           "InitializeCriticalSection", "EnterCriticalSection", "LeaveCriticalSection",
           "GetCurrentProcessId", "GetCurrentThreadId", "TlsAlloc", "TlsGetValue",
           "MultiByteToWideChar", "WideCharToMultiByte", "lstrlenW", "GetFileSize",
           "SetFilePointer", "CreateWindowExW", "ShowWindow", "UpdateWindow",
           "GetMessageW", "DispatchMessageW", "DefWindowProcW", "LoadIconW",
           "LoadCursorW", "RegisterClassExW", "GetDC", "ReleaseDC", "SelectObject",
           "DeleteObject", "CreateFontW", "GetEnvironmentVariableW", "FindResourceW"],
    "android": ["Activity.onCreate", "Activity.setContentView", "View.findViewById",
                "TextView.setText", "Button.setOnClickListener", "Intent.<init>",
                "Context.startActivity", "SharedPreferences.getString",
                "SharedPreferences.edit", "Log.d", "Bundle.getString",
                "RecyclerView.setAdapter", "LayoutInflater.inflate", "Toast.makeText",
                "Handler.post", "AsyncTask.execute", "Context.getResources",
                "Resources.getString", "Fragment.onCreateView", "ViewGroup.addView",
                "SQLiteDatabase.query", "Cursor.moveToNext", "String.format",
                "ArrayList.add", "HashMap.put", "JSONObject.getString",
                "Gson.fromJson", "Glide.load", "OkHttpClient.newCall",
                "NotificationManager.notify"],
}
# anti-debug / packer APIs: correlated with malware in the wild but NOT causal
# (commercial packers and DRM in benign installers use them too)
OBFUSCATION_APIS = {
    "pe": ["IsDebuggerPresent", "NtQueryInformationProcess", "GetTickCount",
           "QueryPerformanceCounter", "OutputDebugStringA", "VirtualQuery",
           "UPX_Stub_Unpack", "CheckRemoteDebuggerPresent"],
    "android": ["Base64.decode", "Class.getDeclaredMethod", "Debug.isDebuggerConnected",
                "System.loadLibrary", "ProGuard_StringDecrypt", "Field.setAccessible"],
}

NUM_APIS = 300


def _build_api_list():
    names = []
    for plat in PLATFORMS:
        for fam in FAMILIES[1:]:
            names += CAUSAL_APIS[plat][fam]
        names += BENIGN_APIS[plat]
        names += OBFUSCATION_APIS[plat]
    names = list(dict.fromkeys(names))
    i = 0
    while len(names) < NUM_APIS:
        plat = "Win32" if i % 2 == 0 else "android"
        names.append(f"{plat}_misc_api_{i // 2:03d}")
        i += 1
    return names[:NUM_APIS]


APIS = _build_api_list()
API2ID = {a: i for i, a in enumerate(APIS)}
FILLER_APIS = {"pe": [a for a in APIS if a.startswith("Win32_misc")],
               "android": [a for a in APIS if a.startswith("android_misc")]}

# Interpretable feature space used by every explanation in the pipeline:
# [ opcode vocabulary (VOCAB_SIZE) | API calls (NUM_APIS) ]
FEATURE_NAMES = [f"op:{o}" for o in OPCODES] + [f"api:{a}" for a in APIS]
NUM_FEATURES = len(FEATURE_NAMES)

# CFG node feature names
CFG_FEATURES = ["block_size", "call_count", "branch_count", "loop_header",
                "crypto_density", "indirect_jump", "string_refs"]
NUM_CFG_FEATURES = len(CFG_FEATURES)


def causal_feature_ids(platform: str, family: str):
    """Ground-truth causal features (indices in the interpretable feature space)."""
    if family == "benign":
        return set()
    ids = set()
    for motif in MOTIFS[platform][family]:
        for tok in motif:
            ids.add(OP2ID[tok])
    for api in CAUSAL_APIS[platform][family]:
        ids.add(VOCAB_SIZE + API2ID[api])
    return ids


def spurious_feature_ids():
    ids = set()
    for plat in PLATFORMS:
        for api in OBFUSCATION_APIS[plat]:
            ids.add(VOCAB_SIZE + API2ID[api])
    return ids
