/* SPDX-License-Identifier: Apache-2.0
 *
 * mock_jni_v422_e4.h — Minimal Clean-Room JNI 1.6 Mock Header for Host C11 Tests
 *
 * Enables compiling & testing src_reflex/harmony_reflex_jni.c and
 * src_audio/q4_audio_jni.c directly on host Linux under GCC/Clang + ASan/UBSan
 * to verify concurrent close() teardown synchronization and jbuf_append()
 * overflow safety (#369 #10).
 */

#ifndef Q4_MOCK_JNI_V422_E4_H
#define Q4_MOCK_JNI_V422_E4_H

#include <stdint.h>

#define JNIEXPORT
#define JNICALL

#define JNI_FALSE       0u
#define JNI_TRUE        1u
#define JNI_OK          0
#define JNI_ERR         (-1)
#define JNI_EDETACHED   (-2)
#define JNI_ABORT       2
#define JNI_VERSION_1_6 0x00010006

typedef uint8_t  jboolean;
typedef int8_t   jbyte;
typedef uint16_t jchar;
typedef int16_t  jshort;
typedef int32_t  jint;
typedef int64_t  jlong;
typedef float    jfloat;
typedef int32_t  jsize;

typedef void    *jobject;
typedef jobject  jclass;
typedef jobject  jstring;
typedef jobject  jarray;
typedef jarray   jbyteArray;
typedef jarray   jshortArray;
typedef jarray   jintArray;
typedef void    *jmethodID;

struct JNINativeInterface_;
typedef const struct JNINativeInterface_ *JNIEnv;

struct JNIInvokeInterface_;
typedef const struct JNIInvokeInterface_ *JavaVM;

struct JNIInvokeInterface_ {
    jint (JNICALL *GetEnv)(JavaVM *vm, void **penv, jint version);
    jint (JNICALL *AttachCurrentThread)(JavaVM *vm, void **penv, void *args);
    jint (JNICALL *DetachCurrentThread)(JavaVM *vm);
};

struct JNINativeInterface_ {
    jboolean      (JNICALL *ExceptionCheck)(JNIEnv *env);
    void          (JNICALL *ExceptionClear)(JNIEnv *env);
    jstring       (JNICALL *NewString)(JNIEnv *env, const jchar *unicode, jsize len);
    jsize         (JNICALL *GetStringLength)(JNIEnv *env, jstring str);
    const jchar  *(JNICALL *GetStringChars)(JNIEnv *env, jstring str, jboolean *isCopy);
    void          (JNICALL *ReleaseStringChars)(JNIEnv *env, jstring str, const jchar *chars);
    jsize         (JNICALL *GetArrayLength)(JNIEnv *env, jarray array);
    jint         *(JNICALL *GetIntArrayElements)(JNIEnv *env, jintArray array, jboolean *isCopy);
    void          (JNICALL *ReleaseIntArrayElements)(JNIEnv *env, jintArray array, jint *elems, jint mode);
    void          (JNICALL *GetIntArrayRegion)(JNIEnv *env, jintArray array, jsize start, jsize len, jint *buf);
    jintArray     (JNICALL *NewIntArray)(JNIEnv *env, jsize len);
    void          (JNICALL *SetIntArrayRegion)(JNIEnv *env, jintArray array, jsize start, jsize len, const jint *buf);
    jshort       *(JNICALL *GetShortArrayElements)(JNIEnv *env, jshortArray array, jboolean *isCopy);
    void          (JNICALL *ReleaseShortArrayElements)(JNIEnv *env, jshortArray array, jshort *elems, jint mode);
    void          (JNICALL *GetShortArrayRegion)(JNIEnv *env, jshortArray array, jsize start, jsize len, jshort *buf);
    jshortArray   (JNICALL *NewShortArray)(JNIEnv *env, jsize len);
    void          (JNICALL *SetShortArrayRegion)(JNIEnv *env, jshortArray array, jsize start, jsize len, const jshort *buf);
    jclass        (JNICALL *GetObjectClass)(JNIEnv *env, jobject obj);
    jmethodID     (JNICALL *GetMethodID)(JNIEnv *env, jclass clazz, const char *name, const char *sig);
    jint          (JNICALL *GetJavaVM)(JNIEnv *env, JavaVM **vm);
    jobject       (JNICALL *NewGlobalRef)(JNIEnv *env, jobject obj);
    void          (JNICALL *DeleteGlobalRef)(JNIEnv *env, jobject globalRef);
    void          (JNICALL *DeleteLocalRef)(JNIEnv *env, jobject localRef);
    jboolean      (JNICALL *CallBooleanMethod)(JNIEnv *env, jobject obj, jmethodID methodID, ...);
};

#endif /* Q4_MOCK_JNI_V422_E4_H */
