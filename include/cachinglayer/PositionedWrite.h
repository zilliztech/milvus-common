// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstddef>
#include <string>

#include "cachinglayer/WriteRateLimiter.h"

namespace milvus::cachinglayer {

// Synchronously writes to a borrowed descriptor at a byte offset. The caller keeps fd and data
// valid until return. Use a positive alignment (1 for buffered I/O) and HIGH, MIDDLE or LOW.
// After repeated empty grants or excessive waiting, the remaining bytes bypass the limit.
// A write failure throws SegcoreError(FileWriteFailed) and may leave a partially written range.
void
PositionedWriteWithRateLimit(int fd, const std::string& filename, io::WriteRateLimiter& rate_limiter,
                             io::Priority priority, size_t alignment_bytes, const void* data, size_t nbyte,
                             size_t file_offset);

}  // namespace milvus::cachinglayer
