/* SPDX-License-Identifier: Apache-2.0
 *
 * mock_jni_av_video.h — Minimal Clean-Room JNI 1.6 Mock Header for Host C11 Tests
 *
 * Enables compiling & testing src_audio/q4_av_video_jni.c directly on host Linux
 * under Clang/GCC, ASan+LSan+UBSan, and TSan with strict ART CheckJNI pending-
 * exception and pin-leak enforcement.
 */

#ifndef Q4_MOCK_JNI_AV_VIDEO_H
#define Q4_MOCK_JNI_AV_VIDEO_H

#include <stdint.h>

#define JNIEXPORT
#define JNICALL

#define JNI_FALSE       0u
#define JNI_TRUE        1u
#define JNI_OK          0
#define JNI_ERR         (-1)
#define JNI_ABORT       2
#define JNI_VERSION_1_6 0x00010006

typedef uint8_t  jboolean;
typedef int8_t   jbyte;
typedef uint16_t jchar;
typedef int16_t  jshort;
typedef int32_t  jint;
typedef int64_t  jlong;
typedef int32_t  jsize;

typedef void    *jobject;
typedef jobject  jclass;
typedef jobject  jstring;
typedef jobject  jarray;
typedef jarray   jbyteArray;
typedef jarray   jshortArray;

struct JNINativeInterface_;
typedef const struct JNINativeInterface_ *JNIEnv;

struct JNINativeInterface_ {
    jboolean      (JNICALL *ExceptionCheck)(JNIEnv *env);
    void          (JNICALL *ExceptionClear)(JNIEnv *env);
    jstring       (JNICALL *NewString)(JNIEnv *env, const jchar *unicode, jsize len);
    jsize         (JNICALL *GetStringLength)(JNIEnv *env, jstring str);
    const jchar  *(JNICALL *GetStringChars)(JNIEnv *env, jstring str, jboolean *isCopy);
    void          (JNICALL *ReleaseStringChars)(JNIEnv *env, jstring str, const jchar *chars);
    jsize         (JNICALL *GetArrayLength)(JNIEnv *env, jarray array);
    jbyte        *(JNICALL *GetByteArrayElements)(JNIEnv *env, jbyteArray array, jboolean *isCopy);
    void          (JNICALL *ReleaseByteArrayElements)(JNIEnv *env, jbyteArray array, jbyte *elems, jint mode);
    jshort       *(JNICALL *GetShortArrayElements)(JNIEnv *env, jshortArray array, jboolean *isCopy);
    void          (JNICALL *ReleaseShortArrayElements)(JNIEnv *env, jshortArray array, jshort *elems, jint mode);
};

#endif /* Q4_MOCK_JNI_AV_VIDEO_H */
