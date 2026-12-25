# Copyright (C) 2019-2020 Zilliz. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under the License

find_package(GTest CONFIG REQUIRED)
find_package(Threads REQUIRED)

set(CACHINGLAYER_TEST_FILES
    ../init_gtest.cpp
    test_dlist.cpp
    test_cache_slot.cpp
    test_tiered_storage_config.cpp
    test_loading_overhead_policy.cpp
    test_loading_overhead_group.cpp
    test_utils.cpp
)

add_executable(cachinglayer_test
    ${CACHINGLAYER_TEST_FILES}
)

target_link_libraries(cachinglayer_test
    GTest::gtest
    GTest::gmock
    milvus-common
    ${COMMON_LINKER_LIBS}
    Threads::Threads
)
if(NOT APPLE)
    target_link_libraries(cachinglayer_test atomic gomp)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(cachinglayer_test PRIVATE "LINKER:--wrap=folly_coro_async_malloc")
endif()

add_test(NAME cachinglayer_test COMMAND cachinglayer_test)

install(TARGETS cachinglayer_test DESTINATION unittest)

add_executable(test_load_admission_controller test_load_admission_controller.cpp test_load_admission_pacer.cpp)
target_link_libraries(test_load_admission_controller PRIVATE
    GTest::gtest_main
    milvus-common
    Threads::Threads
)
if(NOT APPLE)
    target_link_libraries(test_load_admission_controller PRIVATE atomic)
endif()
add_test(NAME test_load_admission_controller COMMAND test_load_admission_controller)
install(TARGETS test_load_admission_controller DESTINATION unittest)
