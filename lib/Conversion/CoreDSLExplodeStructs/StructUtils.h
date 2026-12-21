#ifndef SHORTNAIL_LIB_CONVERSION_COREDSLEXPLODESTRUCTS_STRUCTUTILS_H
#define SHORTNAIL_LIB_CONVERSION_COREDSLEXPLODESTRUCTS_STRUCTUTILS_H

#include "circt/Dialect/HW/HWTypes.h"
#include "mlir/IR/Builders.h"

namespace mlir {
namespace shortnail {

// Appends the types of all scalars contained in the (nested) struct (or scalar)
// `type`, in declaration order
void flattenStructType(Type type, SmallVectorImpl<Type> &scalarTypes);

// Appends all scalars contained in the (nested) struct (or scalar) `value`, in
// declaration order
void flattenStruct(OpBuilder &b, Location loc, Value value,
                   SmallVectorImpl<Value> &scalars);

// Bundles scalars, in declaration order, into a (nested) struct
Value buildStruct(OpBuilder &b, Location loc, circt::hw::StructType type,
                  ValueRange scalars);

} // namespace shortnail
} // namespace mlir

#endif // SHORTNAIL_LIB_CONVERSION_COREDSLEXPLODESTRUCTS_STRUCTUTILS_H
