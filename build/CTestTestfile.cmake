# CMake generated Testfile for 
# Source directory: /home/public/ZZX/CheckPointStore
# Build directory: /home/public/ZZX/CheckPointStore/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test_common "/home/public/ZZX/CheckPointStore/build/test_common")
set_tests_properties(test_common PROPERTIES  _BACKTRACE_TRIPLES "/home/public/ZZX/CheckPointStore/CMakeLists.txt;65;add_test;/home/public/ZZX/CheckPointStore/CMakeLists.txt;0;")
add_test(test_safetensors_parser "/home/public/ZZX/CheckPointStore/build/test_safetensors_parser")
set_tests_properties(test_safetensors_parser PROPERTIES  _BACKTRACE_TRIPLES "/home/public/ZZX/CheckPointStore/CMakeLists.txt;73;add_test;/home/public/ZZX/CheckPointStore/CMakeLists.txt;0;")
add_test(test_recipe "/home/public/ZZX/CheckPointStore/build/test_recipe")
set_tests_properties(test_recipe PROPERTIES  _BACKTRACE_TRIPLES "/home/public/ZZX/CheckPointStore/CMakeLists.txt;78;add_test;/home/public/ZZX/CheckPointStore/CMakeLists.txt;0;")
add_test(test_storage_engine "/home/public/ZZX/CheckPointStore/build/test_storage_engine")
set_tests_properties(test_storage_engine PROPERTIES  _BACKTRACE_TRIPLES "/home/public/ZZX/CheckPointStore/CMakeLists.txt;83;add_test;/home/public/ZZX/CheckPointStore/CMakeLists.txt;0;")
add_test(test_metadata_store "/home/public/ZZX/CheckPointStore/build/test_metadata_store")
set_tests_properties(test_metadata_store PROPERTIES  _BACKTRACE_TRIPLES "/home/public/ZZX/CheckPointStore/CMakeLists.txt;88;add_test;/home/public/ZZX/CheckPointStore/CMakeLists.txt;0;")
add_test(test_compression_engine "/home/public/ZZX/CheckPointStore/build/test_compression_engine")
set_tests_properties(test_compression_engine PROPERTIES  _BACKTRACE_TRIPLES "/home/public/ZZX/CheckPointStore/CMakeLists.txt;93;add_test;/home/public/ZZX/CheckPointStore/CMakeLists.txt;0;")
add_test(test_checkpoint_manager "/home/public/ZZX/CheckPointStore/build/test_checkpoint_manager")
set_tests_properties(test_checkpoint_manager PROPERTIES  _BACKTRACE_TRIPLES "/home/public/ZZX/CheckPointStore/CMakeLists.txt;101;add_test;/home/public/ZZX/CheckPointStore/CMakeLists.txt;0;")
subdirs("_deps/json-build")
