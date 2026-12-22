#include "StructUtils.h"

#include "circt/Dialect/HW/HWOps.h"

using namespace mlir;
using namespace circt;

void mlir::shortnail::flattenStructType(Type type,
                                        SmallVectorImpl<Type> &scalarTypes) {
  auto structType = dyn_cast<hw::StructType>(type);
  if (!structType) {
    scalarTypes.push_back(type);
    return;
  }
  for (const hw::StructType::FieldInfo &member : structType.getElements()) {
    flattenStructType(member.type, scalarTypes);
  }
}

void mlir::shortnail::flattenStruct(OpBuilder &b, Location loc, Value value,
                                    SmallVectorImpl<Value> &scalars) {
  auto type = dyn_cast<hw::StructType>(value.getType());
  if (!type) {
    scalars.push_back(value);
    return;
  }
  for (const hw::StructType::FieldInfo &member : type.getElements()) {
    flattenStruct(b, loc,
                  hw::StructExtractOp::create(b, loc, value, member.name),
                  scalars);
  }
}

// Removes the used scalars from `scalars`
static Value consumeStruct(OpBuilder &b, Location loc, hw::StructType type,
                           ValueRange &scalars) {
  SmallVector<Value> members;
  for (const hw::StructType::FieldInfo &member : type.getElements()) {
    if (auto nested = dyn_cast<hw::StructType>(member.type)) {
      members.push_back(consumeStruct(b, loc, nested, scalars));
    } else {
      members.push_back(scalars.front());
      scalars = scalars.drop_front();
    }
  }
  return hw::StructCreateOp::create(b, loc, type, members);
}

Value mlir::shortnail::buildStruct(OpBuilder &b, Location loc,
                                   hw::StructType type, ValueRange scalars) {
  Value result = consumeStruct(b, loc, type, scalars);
  assert(scalars.empty() && "more scalars than struct members");
  return result;
}
