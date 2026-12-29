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

add_subdirectory(test_cachinglayer)

find_package(GTest CONFIG REQUIRED)
find_package(Threads REQUIRED)

set(ALL_TEST_FILES
    init_gtest.cpp
    OpContextTest.cpp
    test_cachinglayer/test_async_load_executor.cpp
    test_cachinglayer/test_local_file_io_pool.cpp
    test_cachinglayer/test_write_rate_limiter.cpp
    TracerTest.cpp
    StreamTest.cpp
    PtrHashTest.cpp
)

add_executable(all_tests
    ${ALL_TEST_FILES}
)


target_link_libraries(all_tests
    GTest::gtest
    GTest::gmock
    milvus-common
    ${COMMON_LINKER_LIBS}
    Threads::Threads
)
if(NOT APPLE)
    target_link_libraries(all_tests atomic gomp)
endif()

add_test(NAME all_tests COMMAND all_tests)

install(TARGETS all_tests DESTINATION unittest)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LIBAIO_LIBRARY)
    # Interpose the libaio C entry points in this executable only. Exercise
    # the real shared-library pool without duplicating its singleton state.
    add_executable(test_aio_context_pool AioContextPoolTest.cpp)
    target_link_libraries(test_aio_context_pool PRIVATE GTest::gtest milvus-common
        Threads::Threads atomic ${CMAKE_DL_LIBS})
    add_test(NAME test_aio_context_pool COMMAND test_aio_context_pool)
    set_tests_properties(test_aio_context_pool PROPERTIES TIMEOUT 30)
endif()
