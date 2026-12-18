#include <ffi.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define MAX_ARGS 32

typedef struct {
    ffi_cif cif;
    void (*target)(void);
    size_t stride;
    ffi_type *args[MAX_ARGS];
    char kinds[MAX_ARGS];
    char result;
} binding;

static ffi_type *native_type(char kind) {
    switch (kind) {
    case 'v': return &ffi_type_void;
    case '?':
    case 'B': return &ffi_type_uint8;
    case 'b': return &ffi_type_sint8;
    case 'H': return &ffi_type_uint16;
    case 'h': return &ffi_type_sint16;
    case 'I': return &ffi_type_uint32;
    case 'i': return &ffi_type_sint32;
    case 'L': return &ffi_type_uint64;
    case 'l': return &ffi_type_sint64;
    case 'f': return &ffi_type_float;
    case 'd': return &ffi_type_double;
    case 'p': return &ffi_type_pointer;
    default: return NULL;
    }
}

EXPORT binding *bridge_prepare(uintptr_t target, const char *args, char result, size_t stride) {
    size_t argc = strlen(args);
    ffi_type *rtype = native_type(result);
    if (!target || argc > MAX_ARGS || !rtype || stride < sizeof(uint64_t)) {
        return NULL;
    }
    binding *call = malloc(sizeof *call);
    if (!call) {
        return NULL;
    }
    for (size_t i = 0; i < argc; ++i) {
        ffi_type *type = native_type(args[i]);
        if (!type || type == &ffi_type_void) {
            free(call);
            return NULL;
        }
        call->args[i] = type;
        call->kinds[i] = args[i];
    }
    if (ffi_prep_cif(&call->cif, FFI_DEFAULT_ABI, (unsigned)argc, rtype, call->args) != FFI_OK) {
        free(call);
        return NULL;
    }
    call->target = (void (*)(void))target;
    call->stride = stride;
    call->result = result;
    return call;
}

EXPORT void bridge_release(void *call) {
    free(call);
}

/* The opaque parameters and slot buffer match Wasmtime's unchecked callback.
 * This build targets little-endian 64-bit hosts with the default C ABI. */
EXPORT void *bridge_invoke(void *env, void *caller, void *slots, size_t slot_count) {
    (void)caller;
    (void)slot_count;
    binding *call = env;
    unsigned char *slot = slots;
    void *args[MAX_ARGS];
    uint8_t booleans[MAX_ARGS];
    for (unsigned i = 0; i < call->cif.nargs; ++i) {
        if (call->kinds[i] == '?') {
            uint32_t bits;
            memcpy(&bits, slot, sizeof bits);
            booleans[i] = bits != 0;
            args[i] = &booleans[i];
        } else {
            args[i] = slot;
        }
        slot += call->stride;
    }

    /* libffi widens small integral returns to ffi_arg. The union also gives
     * pointers and floating-point results native storage and alignment. */
    union {
        ffi_arg word;
        uint64_t wide;
        float f32;
        double f64;
        void *pointer;
    } result = {0};
    ffi_call(&call->cif, call->target, &result, args);

    switch (call->result) {
    case 'v':
        break;
    case 'p': {
        uint64_t bits = (uintptr_t)result.pointer;
        memcpy(slots, &bits, sizeof bits);
        break;
    }
    case 'l':
    case 'L':
        memcpy(slots, &result.wide, sizeof result.wide);
        break;
    case 'd':
        memcpy(slots, &result.f64, sizeof result.f64);
        break;
    case 'f':
        memcpy(slots, &result.f32, sizeof result.f32);
        break;
    default: {
        uint32_t bits = (uint32_t)result.word;
        memcpy(slots, &bits, sizeof bits);
        break;
    }
    }
    return NULL;
}
