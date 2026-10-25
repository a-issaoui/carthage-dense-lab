// KV8 scale groups (kernels/carthage_kv8.cu writes them, every KV8 reader uses them): one fp16 scale per KV8_GROUP
// consecutive STORED elements of a cache row (the KV1-permuted order), so a row of D values has D / KV8_GROUP scales,
// scale (row r, stored index j) at [r * (D / KV8_GROUP) + j / KV8_GROUP]. 32 = one lane-group of the writer and one
// 32-byte slice of every reader's row access (DT1 score quarter, DT1 V group, decode lane, PA2 tile word).
#pragma once
constexpr int KV8_GROUP = 32;
