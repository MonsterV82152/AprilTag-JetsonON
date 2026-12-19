find_package(JNI QUIET)
if(NOT JNI_FOUND)
  # Headless JDKs have no AWT, which FindJNI treats as a failure; locate the
  # headers directly (we only need jni.h, not libjvm).
  find_path(ATJ_JNI_INCLUDE_DIR jni.h
    HINTS ENV JAVA_HOME
    PATHS
      /usr/lib/jvm/java-21-openjdk-amd64/include
      /usr/lib/jvm/java-17-openjdk-amd64/include
      /usr/lib/jvm/default-java/include
      /usr/lib/jvm/java/include)
  if(ATJ_JNI_INCLUDE_DIR)
    set(JNI_INCLUDE_DIRS "${ATJ_JNI_INCLUDE_DIR}" "${ATJ_JNI_INCLUDE_DIR}/linux")
    set(JNI_FOUND TRUE)
  endif()
endif()

if(JNI_FOUND)
  add_library(atj_jni SHARED atj_jni.cpp)
  target_include_directories(atj_jni PRIVATE ${JNI_INCLUDE_DIRS})
  target_link_libraries(atj_jni PRIVATE atj_reference atj_interface)
  set_target_properties(atj_jni PROPERTIES
    BUILD_RPATH "$ORIGIN/../../detector/reference"
    INSTALL_RPATH "$ORIGIN/../../detector/reference")
else()
  message(STATUS "JNI headers not found - skipping atj_jni")
endif()
