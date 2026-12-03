#ifndef LATTICE_RUNTIME_OPS_INTERNAL_H_
#define LATTICE_RUNTIME_OPS_INTERNAL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "runtime/value.h"

namespace lattice::runtime {

bool IsComplex(DType type);
bool IsFloat(DType type);
bool IsDenseTensor(const Value& value);
bool RequireBool(const Value& value, int line, int column);
bool ValueMatchesType(const Value& value, const std::string& type_name);
std::string ValueTypeName(const Value& value);
void EnsureFiniteOrThrow(const Value& value, int line, int column);
DType PromoteTensorElem(DType lhs, DType rhs, int line, int column);
uint64_t Philox2x32(uint64_t counter, uint64_t key);
uint64_t Threefry2x32(uint64_t counter, uint64_t key);
double Uint64ToUnitDouble(uint64_t value);
double ScalarF64(const Value& value, int line, int column);
std::vector<double> Tensor1DToVector(const Value& value,
                                     int line,
                                     int column);
bool TryBuiltinBlasMatmul(const Value& lhs,
                          const Value& rhs,
                          DType elem,
                          int64_t m,
                          int64_t n,
                          int64_t k,
                          Value* out,
                          std::string* error);

}  // namespace lattice::runtime

#endif  // LATTICE_RUNTIME_OPS_INTERNAL_H_
