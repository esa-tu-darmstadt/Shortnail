#include "shortnail/Conversion/Passes.h"
#include "shortnail/Dialect/CoreDSL/CoreDSLOps.h"

#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"

namespace mlir {
namespace shortnail {
#define GEN_PASS_DEF_COREDSLEXPLODESTRUCTREGISTERS
#include "shortnail/Conversion/Passes.h.inc"
} // namespace shortnail
} // namespace mlir

using namespace mlir;
using namespace mlir::shortnail;
using namespace circt;

// prefix to prepend to the exploded state elements
// an index will be appended to the prefix to avoid name conflicts
#define PREFIX "EXPLODED"

namespace {

// The scalar register / alias that replaces one (nested) struct member
struct ExplodedField {
  StringAttr symbol;
  IntegerType type;
};

// Maps the symbols of exploded registers and aliases to their replacements, in
// declaration order of the struct members
using ExplodedFieldsMap = llvm::StringMap<SmallVector<ExplodedField>>;

} // namespace

// Calls `callback` for every scalar in the struct, in declaration order.
// The passed name consists of `name` and the names of all enclosing members.
static void
forEachScalar(hw::StructType type, const Twine &name,
              function_ref<void(const Twine &, IntegerType)> callback) {
  for (const hw::StructType::FieldInfo &member : type.getElements()) {
    StringRef memberName = member.name.getValue();
    if (auto nested = dyn_cast<hw::StructType>(member.type)) {
      forEachScalar(nested, name + "_" + memberName, callback);
    } else {
      callback(name + "_" + memberName, cast<IntegerType>(member.type));
    }
  }
}

// Replaces all struct registers, and the aliases that reference them, by one
// scalar register / alias per struct member
static ExplodedFieldsMap explodeStateElements(coredsl::ISAXOp isax) {
  ExplodedFieldsMap explodedFields;

  // Different members may be flattened to the same name, e.g. `a.b` and `a_b`,
  // and other symbols may already use the name. Hence, every new symbol gets
  // its own index.
  unsigned symbolCtr = 0;
  auto getUniqueSymbol = [&](const Twine &name) {
    StringAttr symbol;
    do {
      symbol = StringAttr::get(isax.getContext(),
                               Twine(PREFIX) + Twine(symbolCtr++) + "_" + name);
    } while (SymbolTable::lookupSymbolIn(isax, symbol));
    return symbol;
  };

  for (auto reg :
       llvm::make_early_inc_range(isax.getOps<coredsl::RegisterOp>())) {
    auto structType = dyn_cast<hw::StructType>(reg.getRegType());
    if (!structType) {
      continue;
    }
    OpBuilder b(reg);
    auto &fields = explodedFields[reg.getSymName()];
    forEachScalar(structType, reg.getSymName(),
                  [&](const Twine &name, IntegerType type) {
                    auto newReg = cast<coredsl::RegisterOp>(b.clone(*reg));
                    newReg.setSymNameAttr(getUniqueSymbol(name));
                    newReg.setRegType(type);
                    fields.push_back({newReg.getSymNameAttr(), type});
                  });
  }

  for (auto alias :
       llvm::make_early_inc_range(isax.getOps<coredsl::AliasOp>())) {
    auto reg = dyn_cast<coredsl::RegisterOp>(*alias.resolveSymbol());
    if (!reg || !isa<hw::StructType>(reg.getRegType())) {
      continue;
    }
    OpBuilder b(alias);
    auto &fields = explodedFields[alias.getSymName()];
    ArrayRef<ExplodedField> regFields = explodedFields[alias.getRef()];
    forEachScalar(cast<hw::StructType>(reg.getRegType()), alias.getSymName(),
                  [&](const Twine &name, IntegerType type) {
                    auto newAlias = cast<coredsl::AliasOp>(b.clone(*alias));
                    newAlias.setSymNameAttr(getUniqueSymbol(name));
                    newAlias.setRef(regFields[fields.size()].symbol);
                    fields.push_back({newAlias.getSymNameAttr(), type});
                  });
    alias.erase();
  }

  // The aliases are resolved by now, so the registers are no longer needed
  for (auto reg :
       llvm::make_early_inc_range(isax.getOps<coredsl::RegisterOp>())) {
    if (isa<hw::StructType>(reg.getRegType())) {
      reg.erase();
    }
  }
  return explodedFields;
}

// Returns the offsets of a ranged access, starting with the one whose element
// is located in the most significant bits
template <typename AccessOp>
static SmallVector<IntegerAttr> getRangeOffsets(AccessOp op) {
  const int64_t from = op.getFromAttr().getInt();
  const int64_t step = op.reversedAccessOrder() ? 1 : -1;
  Builder b(op.getContext());
  SmallVector<IntegerAttr> offsets;
  for (int64_t i = 0, end = op.getAccessWidth(); i < end; ++i) {
    offsets.push_back(b.getIndexAttr(from + i * step));
  }
  return offsets;
}

// Bundles the scalars into a struct, and removes them from `scalars`
static Value buildStruct(OpBuilder &b, Location loc, hw::StructType type,
                         ArrayRef<Value> &scalars) {
  SmallVector<Value> members;
  for (const hw::StructType::FieldInfo &member : type.getElements()) {
    if (auto nested = dyn_cast<hw::StructType>(member.type)) {
      members.push_back(buildStruct(b, loc, nested, scalars));
    } else {
      members.push_back(scalars.consume_front());
    }
  }
  return hw::StructCreateOp::create(b, loc, type, members);
}

// Appends all scalars contained in the struct (or scalar) `value`
static void flattenStruct(OpBuilder &b, Location loc, Value value,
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

static void rewriteGet(coredsl::GetOp op, ArrayRef<ExplodedField> fields) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  SmallVector<Value> scalars;
  auto readElement = [&](IntegerAttr offset) {
    for (const ExplodedField &field : fields) {
      auto newGet =
          coredsl::GetOp::create(b, loc, field.type, op.getBase(), offset,
                                 /*to=*/nullptr, field.symbol);
      newGet->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      scalars.push_back(newGet);
    }
  };

  Value replacement;
  if (op.hasSingleIdxAccess()) {
    readElement(op.getFromAttr());
    ArrayRef<Value> remaining = scalars;
    replacement = buildStruct(
        b, loc, cast<hw::StructType>(op.getResult().getType()), remaining);
  } else {
    // Ranged accesses return the concatenated bits instead of a struct
    for (IntegerAttr offset : getRangeOffsets(op)) {
      readElement(offset);
    }
    replacement = scalars.front();
    for (Value scalar : llvm::drop_begin(scalars)) {
      replacement = coredsl::ConcatOp::create(b, loc, replacement, scalar);
    }
  }
  op.getResult().replaceAllUsesWith(replacement);
  op.erase();
}

static void rewriteSet(coredsl::SetOp op, ArrayRef<ExplodedField> fields) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  Value value = op.getValue();
  auto writeScalar = [&](const ExplodedField &field, IntegerAttr offset,
                         Value scalar) {
    auto newSet = coredsl::SetOp::create(b, loc, op.getBase(), offset,
                                         /*to=*/nullptr, field.symbol, scalar);
    newSet->setDiscardableAttrs(op->getDiscardableAttrDictionary());
  };

  if (op.hasSingleIdxAccess()) {
    SmallVector<Value> scalars;
    flattenStruct(b, loc, value, scalars);
    for (auto [field, scalar] : llvm::zip_equal(fields, scalars)) {
      writeScalar(field, op.getFromAttr(), scalar);
    }
  } else {
    // Ranged accesses take the concatenated bits instead of a struct
    unsigned bitPos = value.getType().getIntOrFloatBitWidth();
    for (IntegerAttr offset : getRangeOffsets(op)) {
      for (const ExplodedField &field : fields) {
        const unsigned width = field.type.getWidth();
        bitPos -= width;
        Value scalar = coredsl::BitExtractOp::create(
            b, loc, b.getIntegerType(width, /*isSigned=*/false),
            /*base=*/nullptr, b.getIndexAttr(bitPos + width - 1),
            b.getIndexAttr(bitPos), value);
        if (field.type.isSigned()) {
          scalar = coredsl::CastOp::create(b, loc, field.type, scalar);
        }
        writeScalar(field, offset, scalar);
      }
    }
  }
  op.erase();
}

namespace {

struct CoreDSLExplodeStructRegisters
    : public mlir::shortnail::impl::CoreDSLExplodeStructRegistersBase<
          CoreDSLExplodeStructRegisters> {
  using CoreDSLExplodeStructRegistersBase::CoreDSLExplodeStructRegistersBase;

  void runOnOperation() override {
    coredsl::ISAXOp isax = getOperation();
    const ExplodedFieldsMap explodedFields = explodeStateElements(isax);

    isax.walk([&](Operation *op) {
      if (auto getOp = dyn_cast<coredsl::GetOp>(op)) {
        auto found = explodedFields.find(getOp.getSym());
        if (found != explodedFields.end()) {
          rewriteGet(getOp, found->second);
        }
      } else if (auto setOp = dyn_cast<coredsl::SetOp>(op)) {
        auto found = explodedFields.find(setOp.getSym());
        if (found != explodedFields.end()) {
          rewriteSet(setOp, found->second);
        }
      }
    });
  }
};

} // namespace
