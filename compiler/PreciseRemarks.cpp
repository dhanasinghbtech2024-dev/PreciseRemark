//===- PreciseRemarks.cpp - LLVM pass: precise vectorization remarks ------===//
//
// v2 of our loadable LLVM 18 (new pass manager) analysis plugin that runs
// inside Clang's -O3 pipeline immediately BEFORE the loop vectorizer.
//
// For every innermost loop it inspects LLVM's own analyses (LoopAccessAnalysis,
// ScalarEvolution, LoopInfo, IR structure) and emits structured, source-
// grounded, actionable optimization remarks covering ALL major vectorization
// blocker classes on TSVC:
//
//   1. Memory dependences (WAR / RAW / WAW / unknown-direction)
//      - True temporal order (fixes lexical-order inversion on backward deps)
//      - Exact source expression snippets (e.g. a[i+1], b[i-1]) from DebugLoc
//      - Element distance from ScalarEvolution
//      - Distinguishes same-statement self-recurrence vs. cross-statement flow
//        vs. ForwardButPreventsForwarding (distributable!)
//      - Identifies independent stores that can be distributed into a separate
//        vectorizable loop
//   2. Non-reduction carried / live-out scalars & wrap-around indices
//      (e.g. s123, s2251, s254, s255, s291, s292, s3112, s341, s342)
//   3. LoopAccessAnalysis failures & non-affine bounds (e.g. s4117)
//   4. Structural blockers: early exits / unknown trip count (s482),
//      switch statements (s442), non-vectorizable calls
//   5. Control-flow / coupled-stride / FP-order cost-model blockers
//      (e.g. s124, s128, s253, s271..s2712, s441, s443, s453)
//
// Strictly read-only: returns PreservedAnalyses::all() (IR & assembly are
// byte-identical with and without the plugin).
//
// Build: sh compiler/build.sh    Use: see compiler/README.md
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Analysis/LoopAccessAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

using namespace llvm;

#define DEBUG_TYPE "precise-remarks"

namespace {

using Dep = MemoryDepChecker::Dependence;

// Simple per-run cache of source file lines so we can print real source
// expressions (e.g. "a[i+1]") instead of only "load of 'a'".
class SourceSnippetCache {
  StringMap<std::vector<std::string>> Cache;

  const std::vector<std::string> *loadFile(StringRef Path) {
    auto It = Cache.find(Path);
    if (It != Cache.end())
      return &It->second;

    std::vector<std::string> Lines;
    auto BufOrErr = MemoryBuffer::getFile(Path);
    if (BufOrErr) {
      StringRef Content = (*BufOrErr)->getBuffer();
      size_t Start = 0;
      while (Start <= Content.size()) {
        size_t NL = Content.find('\n', Start);
        if (NL == StringRef::npos) {
          Lines.push_back(Content.substr(Start).rtrim("\r").str());
          break;
        }
        Lines.push_back(Content.substr(Start, NL - Start).rtrim("\r").str());
        Start = NL + 1;
      }
    }
    auto Res = Cache.try_emplace(Path, std::move(Lines));
    return &Res.first->second;
  }

public:
  // Extract an array subscript or identifier expression around (Line, Col).
  std::string exprAt(const Instruction *I, const std::string &Fallback) {
    const DebugLoc &DL = I->getDebugLoc();
    if (!DL)
      return Fallback;
    const DILocation *Loc = DL.get();
    if (!Loc)
      return Fallback;

    std::string FullPath;
    StringRef File = Loc->getFilename();
    StringRef Dir = Loc->getDirectory();
    if (File.empty())
      return Fallback;
    if (File.starts_with("/") || Dir.empty())
      FullPath = File.str();
    else
      FullPath = (Dir + "/" + File).str();

    const auto *Lines = loadFile(FullPath);
    unsigned LineNo = Loc->getLine();
    unsigned ColNo = Loc->getColumn();
    if (!Lines || LineNo == 0 || LineNo > Lines->size() || ColNo == 0)
      return Fallback;

    const std::string &L = (*Lines)[LineNo - 1];
    size_t Pos = static_cast<size_t>(ColNo - 1);
    if (Pos >= L.size())
      return Fallback;

    // Walk backward if DebugLoc points at '=', whitespace, '[', or ']'
    // so StoreInst locations (which Clang places on '=') capture "a[i]".
    size_t Start = Pos;
    if (Start > 0 && (L[Start] == '[' || L[Start] == ']' ||
                      L[Start] == ' ' || L[Start] == '=')) {
      size_t Back = Start;
      while (Back > 0 && (L[Back] == ' ' || L[Back] == '='))
        --Back;
      if (Back < L.size() && L[Back] == ']') {
        int Depth = 0;
        while (true) {
          if (L[Back] == ']')
            ++Depth;
          else if (L[Back] == '[') {
            --Depth;
            if (Depth == 0)
              break;
          }
          if (Back == 0)
            break;
          --Back;
        }
      }
      if (Back < L.size() && L[Back] == '[') {
        while (Back > 0 && (std::isalnum(static_cast<unsigned char>(L[Back - 1])) ||
                            L[Back - 1] == '_'))
          --Back;
        Start = Back;
      }
    }

    // Grab identifier + optional balanced [...] subscript.
    if (Start < L.size() &&
        (std::isalpha(static_cast<unsigned char>(L[Start])) || L[Start] == '_')) {
      size_t End = Start;
      while (End < L.size() &&
             (std::isalnum(static_cast<unsigned char>(L[End])) || L[End] == '_'))
        ++End;
      size_t WS = End;
      while (WS < L.size() && L[WS] == ' ')
        ++WS;
      if (WS < L.size() && L[WS] == '[') {
        int Depth = 0;
        size_t J = WS;
        while (J < L.size()) {
          if (L[J] == '[')
            ++Depth;
          else if (L[J] == ']') {
            --Depth;
            if (Depth == 0) {
              return L.substr(Start, J - Start + 1);
            }
          }
          ++J;
        }
      }
      return L.substr(Start, End - Start);
    }

    return Fallback;
  }

  std::string lineText(const DebugLoc &DL) {
    if (!DL)
      return "";
    const DILocation *Loc = DL.get();
    if (!Loc)
      return "";
    StringRef File = Loc->getFilename();
    StringRef Dir = Loc->getDirectory();
    if (File.empty())
      return "";
    std::string FullPath =
        (File.starts_with("/") || Dir.empty()) ? File.str() : (Dir + "/" + File).str();
    const auto *Lines = loadFile(FullPath);
    unsigned LineNo = Loc->getLine();
    if (!Lines || LineNo == 0 || LineNo > Lines->size())
      return "";
    StringRef Trimmed = StringRef((*Lines)[LineNo - 1]).trim();
    if (Trimmed.size() > 90)
      return Trimmed.substr(0, 90).str() + "...";
    return Trimmed.str();
  }
};

static std::string arrayName(const Instruction *I) {
  const Value *Ptr = getLoadStorePointerOperand(I);
  if (!Ptr)
    return "<unknown>";
  const Value *Obj = getUnderlyingObject(Ptr);
  if (Obj && Obj->hasName())
    return Obj->getName().str();
  return "<unnamed-array>";
}

static std::string where(const Instruction *I) {
  if (const DebugLoc &DL = I->getDebugLoc())
    return "line " + std::to_string(DL.getLine()) + ":" +
           std::to_string(DL.getCol());
  return "unknown location";
}

static unsigned lineOf(const Instruction *I) {
  if (const DebugLoc &DL = I->getDebugLoc())
    return DL.getLine();
  return 0;
}

static const char *verdict(Dep::DepType T) {
  switch (T) {
  case Dep::NoDep:
    return "no dependence";
  case Dep::Unknown:
    return "unknown (analysis could not prove safety)";
  case Dep::IndirectUnsafe:
    return "indirect/unsafe access pattern";
  case Dep::Forward:
    return "forward (safe)";
  case Dep::ForwardButPreventsForwarding:
    return "forward, blocks store-to-load forwarding (distributable)";
  case Dep::Backward:
    return "backward loop-carried (prevents vectorization)";
  case Dep::BackwardVectorizable:
    return "backward, vectorizable at limited width";
  case Dep::BackwardVectorizableButPreventsForwarding:
    return "backward, vectorizable at limited width, blocks forwarding";
  }
  return "?";
}

static std::string findIndependentStores(Loop *L,
                                         const SmallSet<std::string, 8> &DepArrays) {
  SmallVector<std::string, 4> Indep;
  SmallSet<std::string, 8> Seen;
  for (BasicBlock *BB : L->blocks()) {
    for (Instruction &I : *BB) {
      auto *SI = dyn_cast<StoreInst>(&I);
      if (!SI)
        continue;
      std::string Name = arrayName(SI);
      if (Name.empty() || Name[0] == '<' || DepArrays.count(Name) || Seen.count(Name))
        continue;
      Seen.insert(Name);
      Indep.push_back("'" + Name + "' (" + where(SI) + ")");
    }
  }
  if (Indep.empty())
    return "";
  std::string Out;
  for (size_t i = 0; i < Indep.size(); ++i) {
    if (i > 0)
      Out += ", ";
    Out += Indep[i];
  }
  return Out;
}

// Check whether a loop-header PHI is a simple canonical integer induction var.
static bool isCanonicalIV(PHINode &PN, Loop *L, ScalarEvolution &SE) {
  if (!PN.getType()->isIntegerTy())
    return false;
  const SCEV *S = SE.getSCEV(&PN);
  const auto *AR = dyn_cast<SCEVAddRecExpr>(S);
  if (!AR || AR->getLoop() != L)
    return false;
  const SCEV *Step = AR->getStepRecurrence(SE);
  if (const auto *C = dyn_cast<SCEVConstant>(Step)) {
    int64_t V = C->getAPInt().getSExtValue();
    return V == 1 || V == -1;
  }
  return false;
}

// True if a PHI is used as the backedge value of a wrap-around recurrence:
// e.g. s = b[i]+c[i]; next iter reads previous s (s2251, s254, s255, s291, s292).
static bool isUsedOutsideLoop(PHINode &PN, Loop *L) {
  for (User *U : PN.users()) {
    if (auto *UI = dyn_cast<Instruction>(U)) {
      if (!L->contains(UI->getParent()))
        return true;
    }
  }
  return false;
}

// Returns true if PN participates in a simple associative float/int reduction,
// including LLVM's fused llvm.fmuladd/minnum/maxnum intrinsics (s313, s314,
// s316) and unrolled associative reduction chains (s352).
static bool feedsPHI(Value *V, PHINode *Target, Loop *L,
                     SmallPtrSetImpl<Value *> &Visited, unsigned Depth = 0) {
  if (Depth > 12 || !V)
    return false;
  if (V == Target)
    return true;
  if (!Visited.insert(V).second)
    return false;
  auto *I = dyn_cast<Instruction>(V);
  if (!I || !L->contains(I->getParent()))
    return false;
  if (auto *BO = dyn_cast<BinaryOperator>(I)) {
    auto Op = BO->getOpcode();
    if (Op == Instruction::Add || Op == Instruction::Mul ||
        Op == Instruction::FAdd || Op == Instruction::FMul ||
        Op == Instruction::Or || Op == Instruction::And ||
        Op == Instruction::Xor) {
      return feedsPHI(BO->getOperand(0), Target, L, Visited, Depth + 1) ||
             feedsPHI(BO->getOperand(1), Target, L, Visited, Depth + 1);
    }
  }
  if (auto *II = dyn_cast<IntrinsicInst>(I)) {
    Intrinsic::ID ID = II->getIntrinsicID();
    if (ID == Intrinsic::fmuladd || ID == Intrinsic::fma)
      return feedsPHI(II->getArgOperand(2), Target, L, Visited, Depth + 1);
    if (ID == Intrinsic::minnum || ID == Intrinsic::maxnum ||
        ID == Intrinsic::minimum || ID == Intrinsic::maximum) {
      return feedsPHI(II->getArgOperand(0), Target, L, Visited, Depth + 1) ||
             feedsPHI(II->getArgOperand(1), Target, L, Visited, Depth + 1);
    }
  }
  if (auto *SI = dyn_cast<SelectInst>(I)) {
    return feedsPHI(SI->getTrueValue(), Target, L, Visited, Depth + 1) ||
           feedsPHI(SI->getFalseValue(), Target, L, Visited, Depth + 1);
  }
  return false;
}

// Check whether a SelectInst implements a min/max or last-match-index reduction step
// (handles both single-step and unrolled chains).
static bool isMinMaxSelect(const SelectInst *SI, const PHINode *PN) {
  const auto *Cmp = dyn_cast<CmpInst>(SI->getCondition());
  if (!Cmp)
    return false;
  const Value *T = SI->getTrueValue();
  const Value *F = SI->getFalseValue();
  // FP/int min/max: select (cmp a, b), a, b (or swapped operands).
  const Value *L = Cmp->getOperand(0);
  const Value *R = Cmp->getOperand(1);
  if ((T == L && F == R) || (T == R && F == L)) {
    if (Cmp->isRelational())
      return true;
  }
  (void)PN;
  return false;
}

static bool isArgMinMaxOrLastIndexSelect(const SelectInst *SI, const PHINode *PN,
                                         Loop *L) {
  // Select picking between an IV-derived value and the carried scalar PN.
  const Value *T = SI->getTrueValue();
  const Value *F = SI->getFalseValue();
  if (T != PN && F != PN)
    return false;
  const Value *Cand = (T == PN) ? F : T;
  // Unwrap trunc/zext/sext on candidate index (e.g. trunc i64 %iv to i32).
  while (auto *Cast = dyn_cast<CastInst>(Cand))
    Cand = Cast->getOperand(0);
  auto *CandPN = dyn_cast<PHINode>(Cand);
  if (!CandPN || CandPN->getParent() != L->getHeader())
    return false;
  // Ensure the condition compares something in the loop (not just a loop-invariant check).
  return isa<CmpInst>(SI->getCondition());
}

enum class ReductionKind {
  None,
  Arithmetic,
  FPReduction,
  MinMax,
  ArgMinMax,
  LastMatchIndex
};

static ReductionKind classifyReductionPHI(PHINode &PN, Loop *L) {
  if (PN.getNumIncomingValues() != 2)
    return ReductionKind::None;
  BasicBlock *Latch = L->getLoopLatch();
  if (!Latch)
    return ReductionKind::None;
  Value *BackVal = PN.getIncomingValueForBlock(Latch);
  if (!BackVal)
    return ReductionKind::None;
  if (auto *BO = dyn_cast<BinaryOperator>(BackVal)) {
    auto Op = BO->getOpcode();
    bool IsRedOp = (Op == Instruction::Add || Op == Instruction::Mul ||
                    Op == Instruction::FAdd || Op == Instruction::FMul ||
                    Op == Instruction::Or || Op == Instruction::And ||
                    Op == Instruction::Xor);
    if (IsRedOp && (BO->getOperand(0) == &PN || BO->getOperand(1) == &PN))
      return PN.getType()->isFloatingPointTy() ? ReductionKind::FPReduction
                                               : ReductionKind::Arithmetic;
  }
  if (auto *II = dyn_cast<IntrinsicInst>(BackVal)) {
    Intrinsic::ID ID = II->getIntrinsicID();
    if ((ID == Intrinsic::fmuladd || ID == Intrinsic::fma) &&
        II->getArgOperand(2) == &PN)
      return ReductionKind::FPReduction;
    if ((ID == Intrinsic::minnum || ID == Intrinsic::maxnum ||
         ID == Intrinsic::minimum || ID == Intrinsic::maximum) &&
        (II->getArgOperand(0) == &PN || II->getArgOperand(1) == &PN))
      return ReductionKind::MinMax;
  }
  // Unrolled associative chain (e.g., s352 dot product unrolled by 5 via fmuladd/fadd,
  // or unrolled s314/s316 min/max select chains).
  SmallPtrSet<Value *, 16> Visited;
  if (feedsPHI(BackVal, &PN, L, Visited)) {
    if (auto *BO = dyn_cast<BinaryOperator>(BackVal)) {
      auto Op = BO->getOpcode();
      if (Op == Instruction::FAdd || Op == Instruction::FMul)
        return ReductionKind::FPReduction;
      if (Op == Instruction::Add || Op == Instruction::Mul ||
          Op == Instruction::Or || Op == Instruction::And ||
          Op == Instruction::Xor)
        return ReductionKind::Arithmetic;
    }
    if (auto *II = dyn_cast<IntrinsicInst>(BackVal)) {
      Intrinsic::ID ID = II->getIntrinsicID();
      if (ID == Intrinsic::fmuladd || ID == Intrinsic::fma)
        return ReductionKind::FPReduction;
      if (ID == Intrinsic::minnum || ID == Intrinsic::maxnum ||
          ID == Intrinsic::minimum || ID == Intrinsic::maximum)
        return ReductionKind::MinMax;
    }
    if (auto *SI = dyn_cast<SelectInst>(BackVal)) {
      if (isMinMaxSelect(SI, &PN))
        return ReductionKind::MinMax;
      if (PN.getType()->isIntegerTy() && isArgMinMaxOrLastIndexSelect(SI, &PN, L)) {
        // Distinguish argmin/argmax (condition uses a companion min/max value PHI)
        // from find-last-match index (condition compares loaded element vs threshold).
        if (auto *Cmp = dyn_cast<CmpInst>(SI->getCondition())) {
          for (unsigned op = 0; op < 2; ++op) {
            if (isa<PHINode>(Cmp->getOperand(op)) ||
                isa<SelectInst>(Cmp->getOperand(op)))
              return ReductionKind::ArgMinMax;
          }
        }
        return ReductionKind::LastMatchIndex;
      }
      // Unrolled integer index select chain (e.g. s315 unrolled by 2 or s331 unrolled by 4).
      if (PN.getType()->isIntegerTy()) {
        // Check if every step on the back-edge is a select sharing a comparison.
        Value *Cur = BackVal;
        bool AllIdxSelects = true;
        bool SawCompanionPhi = false;
        unsigned Steps = 0;
        while (Cur != &PN && Steps < 8) {
          auto *CSel = dyn_cast<SelectInst>(Cur);
          if (!CSel) {
            AllIdxSelects = false;
            break;
          }
          if (auto *Cmp = dyn_cast<CmpInst>(CSel->getCondition())) {
            for (unsigned op = 0; op < 2; ++op) {
              if (isa<PHINode>(Cmp->getOperand(op)) ||
                  isa<SelectInst>(Cmp->getOperand(op)))
                SawCompanionPhi = true;
            }
          }
          Value *T = CSel->getTrueValue();
          Value *F = CSel->getFalseValue();
          // One branch should be an IV/trunc(IV), the other continues the chain.
          auto isIVExpr = [&](Value *V) {
            while (auto *C = dyn_cast<CastInst>(V))
              V = C->getOperand(0);
            if (auto *CPN = dyn_cast<PHINode>(V))
              return CPN->getParent() == L->getHeader() && CPN != &PN;
            if (auto *Add = dyn_cast<BinaryOperator>(V)) {
              Value *LHS = Add->getOperand(0);
              while (auto *C = dyn_cast<CastInst>(LHS))
                LHS = C->getOperand(0);
              if (auto *CPN = dyn_cast<PHINode>(LHS))
                return Add->getOpcode() == Instruction::Add &&
                       isa<ConstantInt>(Add->getOperand(1)) &&
                       CPN->getParent() == L->getHeader() && CPN != &PN;
            }
            return false;
          };
          if (isIVExpr(T))
            Cur = F;
          else if (isIVExpr(F))
            Cur = T;
          else {
            AllIdxSelects = false;
            break;
          }
          ++Steps;
        }
        if (AllIdxSelects && Cur == &PN && Steps > 0)
          return SawCompanionPhi ? ReductionKind::ArgMinMax
                                 : ReductionKind::LastMatchIndex;
      }
    }
  }
  return ReductionKind::None;
}

static bool isSimpleReductionPHI(PHINode &PN, Loop *L) {
  return classifyReductionPHI(PN, L) != ReductionKind::None;
}

static bool isConstantStepFPAccum(PHINode &PN, Loop *L) {
  BasicBlock *Latch = L->getLoopLatch();
  if (!Latch)
    return false;
  Value *BackVal = PN.getIncomingValueForBlock(Latch);
  if (auto *BO = dyn_cast<BinaryOperator>(BackVal)) {
    if (BO->getOpcode() == Instruction::FAdd || BO->getOpcode() == Instruction::FMul) {
      Value *Other = (BO->getOperand(0) == &PN) ? BO->getOperand(1)
                    : (BO->getOperand(1) == &PN) ? BO->getOperand(0)
                                                 : nullptr;
      return Other && isa<ConstantFP>(Other);
    }
  }
  return false;
}

// Emit a diagnostic if a loop contains conditional stores or non-trivial
// branches that can defeat Clang's if-conversion or vectorization cost model.
struct LoopStructureInfo {
  bool HasSwitch = false;
  bool HasEarlyExit = false;
  bool HasConditionalStore = false;
  bool HasSelectInLoop = false;
  bool HasMultiBlockBranch = false;
  bool HasNonUnitOrCoupledStride = false;
  bool HasOrderedFPAccum = false;
  bool HasConstStepFPAccum = false;
  bool HasMinMaxRed = false;
  bool HasArgMinMaxRed = false;
  bool HasLastIndexRed = false;
  bool HasNonVecCall = false;
  Instruction *SwitchInstPtr = nullptr;
  Instruction *ExitInstPtr = nullptr;
  Instruction *CondStoreInstPtr = nullptr;
  Instruction *SelectInstPtr = nullptr;
  Instruction *MultiBranchInstPtr = nullptr;
  Instruction *StrideInstPtr = nullptr;
  Instruction *FPAccumInstPtr = nullptr;
  Instruction *MinMaxInstPtr = nullptr;
  Instruction *ArgMinMaxInstPtr = nullptr;
  Instruction *LastIndexInstPtr = nullptr;
  Instruction *CallInstPtr = nullptr;
};

static std::string findReadAndWrittenArrays(Loop *L,
                                            const SmallSet<std::string, 8> &Exclude) {
  SmallSet<std::string, 8> Loads, Stores;
  for (BasicBlock *BB : L->blocks()) {
    for (Instruction &I : *BB) {
      if (auto *LI = dyn_cast<LoadInst>(&I)) {
        std::string N = arrayName(LI);
        if (!N.empty() && N[0] != '<')
          Loads.insert(N);
      } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
        std::string N = arrayName(SI);
        if (!N.empty() && N[0] != '<')
          Stores.insert(N);
      }
    }
  }
  SmallVector<std::string, 4> Both;
  for (const std::string &N : Stores) {
    if (Loads.count(N) && !Exclude.count(N))
      Both.push_back("'" + N + "'");
  }
  std::string Out;
  for (size_t i = 0; i < Both.size(); ++i) {
    if (i > 0)
      Out += ", ";
    Out += Both[i];
  }
  return Out;
}

static LoopStructureInfo inspectStructure(Loop *L, ScalarEvolution &SE) {
  LoopStructureInfo Info;
  BasicBlock *Header = L->getHeader();
  BasicBlock *Latch = L->getLoopLatch();

  SmallVector<BasicBlock *, 4> Exiting;
  L->getExitingBlocks(Exiting);
  if (Exiting.size() > 1) {
    Info.HasEarlyExit = true;
    for (BasicBlock *BB : Exiting) {
      if (BB != Latch && BB->getTerminator()) {
        Info.ExitInstPtr = BB->getTerminator();
        break;
      }
    }
  }

  if (L->getNumBlocks() > 1 && Header && Header->getTerminator()) {
    Info.HasMultiBlockBranch = true;
    Info.MultiBranchInstPtr = Header->getTerminator();
  }

  SmallSet<int64_t, 4> DistinctStoreSteps;
  Instruction *NonUnitStorePtr = nullptr;

  for (BasicBlock *BB : L->blocks()) {
    if (auto *SW = dyn_cast<SwitchInst>(BB->getTerminator())) {
      Info.HasSwitch = true;
      Info.SwitchInstPtr = SW;
    }
    for (Instruction &I : *BB) {
      if (auto *Sel = dyn_cast<SelectInst>(&I)) {
        if (Sel->getType()->isFloatingPointTy() ||
            Sel->getType()->isIntegerTy(32) ||
            Sel->getType()->isPointerTy()) {
          Info.HasSelectInLoop = true;
          if (!Info.SelectInstPtr)
            Info.SelectInstPtr = Sel;
        }
      }
      if (auto *SI = dyn_cast<StoreInst>(&I)) {
        if (BB != Header && BB != Latch) {
          Info.HasConditionalStore = true;
          if (!Info.CondStoreInstPtr)
            Info.CondStoreInstPtr = SI;
        }
        // Track store pointer strides: flag step > 2x elem size, variable step,
        // OR coupled dual-step IVs (e.g. a[i] step 1 + b[k] step 2 as in s128).
        const Value *Ptr = SI->getPointerOperand();
        const SCEV *S = SE.getSCEV(const_cast<Value *>(Ptr));
        if (const auto *AR = dyn_cast<SCEVAddRecExpr>(S)) {
          if (AR->getLoop() == L) {
            if (const auto *Step = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE))) {
              uint64_t ElemSz = SI->getModule()->getDataLayout().getTypeStoreSize(
                  SI->getValueOperand()->getType());
              int64_t AbsStep = std::llabs(Step->getAPInt().getSExtValue());
              if (ElemSz && AbsStep > 0) {
                DistinctStoreSteps.insert(AbsStep);
                if (AbsStep > static_cast<int64_t>(ElemSz) && !NonUnitStorePtr)
                  NonUnitStorePtr = SI;
              }
              if (ElemSz && AbsStep > static_cast<int64_t>(2 * ElemSz)) {
                Info.HasNonUnitOrCoupledStride = true;
                if (!Info.StrideInstPtr)
                  Info.StrideInstPtr = SI;
              }
            } else {
              Info.HasNonUnitOrCoupledStride = true;
              if (!Info.StrideInstPtr)
                Info.StrideInstPtr = SI;
            }
          }
        }
      }
      if (auto *CI = dyn_cast<CallBase>(&I)) {
        if (!isa<IntrinsicInst>(CI) && !CI->onlyReadsMemory()) {
          Info.HasNonVecCall = true;
          if (!Info.CallInstPtr)
            Info.CallInstPtr = CI;
        }
      }
    }
  }

  if (DistinctStoreSteps.size() >= 2 && NonUnitStorePtr) {
    Info.HasNonUnitOrCoupledStride = true;
    if (!Info.StrideInstPtr)
      Info.StrideInstPtr = NonUnitStorePtr;
  }

  if (Header && Latch) {
    for (PHINode &PN : Header->phis()) {
      ReductionKind RK = classifyReductionPHI(PN, L);
      Value *BackVal = PN.getIncomingValueForBlock(Latch);
      auto *BackInst = dyn_cast_or_null<Instruction>(BackVal);
      if (RK == ReductionKind::FPReduction && PN.getType()->isFloatingPointTy() && BackInst) {
        bool NeedsFastMath = false;
        if (auto *BO = dyn_cast<BinaryOperator>(BackInst)) {
          NeedsFastMath = (BO->getOpcode() == Instruction::FAdd ||
                           BO->getOpcode() == Instruction::FMul) &&
                          !BO->hasAllowReassoc();
        } else if (auto *II = dyn_cast<IntrinsicInst>(BackInst)) {
          Intrinsic::ID ID = II->getIntrinsicID();
          NeedsFastMath = (ID == Intrinsic::fmuladd || ID == Intrinsic::fma) &&
                          !II->hasAllowReassoc();
        }
        if (NeedsFastMath) {
          Info.HasOrderedFPAccum = true;
          if (isConstantStepFPAccum(PN, L))
            Info.HasConstStepFPAccum = true;
          if (!Info.FPAccumInstPtr)
            Info.FPAccumInstPtr = BackInst;
        }
      } else if (RK == ReductionKind::MinMax && BackInst) {
        Info.HasMinMaxRed = true;
        if (!Info.MinMaxInstPtr)
          Info.MinMaxInstPtr = BackInst;
      } else if (RK == ReductionKind::ArgMinMax && BackInst) {
        Info.HasArgMinMaxRed = true;
        if (!Info.ArgMinMaxInstPtr)
          Info.ArgMinMaxInstPtr = BackInst;
      } else if (RK == ReductionKind::LastMatchIndex && BackInst) {
        Info.HasLastIndexRed = true;
        if (!Info.LastIndexInstPtr)
          Info.LastIndexInstPtr = BackInst;
      }
    }
  }

  return Info;
}

// Detect carried scalar PHIs that are NOT simple induction variables or
// reductions (the exact cause of LLVM's "value that could not be identified as
// reduction is used outside the loop" on s123, s2251, s254, s255, s291, s292,
// s3112, s341, s342).
struct CarriedScalarInfo {
  PHINode *PN;
  bool UsedAsIndex;
  bool UsedOutside;
  bool IsWrapAround;
  bool IsConditionalUpdate;
  Instruction *SampleUse;
};

static SmallVector<CarriedScalarInfo, 4>
findCarriedScalars(Loop *L, ScalarEvolution &SE) {
  SmallVector<CarriedScalarInfo, 4> Result;
  BasicBlock *Header = L->getHeader();
  BasicBlock *Latch = L->getLoopLatch();
  if (!Header || !Latch)
    return Result;

  unsigned StoreCount = 0;
  for (BasicBlock *BB : L->blocks())
    for (Instruction &I : *BB)
      if (isa<StoreInst>(&I))
        ++StoreCount;

  for (PHINode &PN : Header->phis()) {
    if (isCanonicalIV(PN, L, SE))
      continue;
    if (PN.getNumIncomingValues() != 2)
      continue;

    Value *BackVal = PN.getIncomingValueForBlock(Latch);
    bool UsedOut = isUsedOutsideLoop(PN, L);
    bool UsedAsIdx = false;
    Instruction *SampleUse = nullptr;
    for (User *U : PN.users()) {
      auto *UI = dyn_cast<Instruction>(U);
      if (!UI || !L->contains(UI->getParent()))
        continue;
      if (!SampleUse)
        SampleUse = UI;
      if (isa<GetElementPtrInst>(UI))
        UsedAsIdx = true;
      if (isa<SExtInst>(UI) || isa<ZExtInst>(UI)) {
        for (User *UU : UI->users()) {
          if (isa<GetElementPtrInst>(UU)) {
            UsedAsIdx = true;
            if (!SampleUse)
              SampleUse = cast<Instruction>(UU);
          }
        }
      }
    }

    if (isSimpleReductionPHI(PN, L))
      continue;

    // Detect pointer-typed wrap-around PHI (e.g. s254: x.0.in = phi ptr [ &b[LEN-1], &b[i] ]).
    bool IsWrapPtr = PN.getType()->isPointerTy() && isa<GetElementPtrInst>(BackVal);
    if (IsWrapPtr) {
      const SCEV *S = SE.getSCEV(&PN);
      if (isa<SCEVAddRecExpr>(S))
        IsWrapPtr = false; // ordinary pointer IV, not wrap-around
    }

    bool IsCondUpd = isa<SelectInst>(BackVal) || isa<PHINode>(BackVal);
    bool IsWrap = IsWrapPtr || (!IsCondUpd &&
                  (isa<LoadInst>(BackVal) || isa<BinaryOperator>(BackVal) ||
                   isa<PHINode>(BackVal)));

    // Avoid false alarm on Clang-vectorizable 1-store first-order float recurrences
    // (e.g. s252: t = s; a[i] = s + t;), which LLVM 18 handles via vector.recur.
    if (PN.getType()->isFloatingPointTy() && !UsedOut && !UsedAsIdx &&
        !IsCondUpd && StoreCount == 1 && L->getNumBlocks() == 1)
      continue;

    if (!UsedAsIdx && !UsedOut && !IsCondUpd && !IsWrapPtr &&
        !PN.getType()->isFloatingPointTy())
      continue;

    if (!UsedOut && !IsCondUpd && !IsWrapPtr && !PN.getType()->isFloatingPointTy()) {
      const SCEV *S = SE.getSCEV(&PN);
      if (const auto *AR = dyn_cast<SCEVAddRecExpr>(S)) {
        if (AR->getLoop() == L && isa<SCEVConstant>(AR->getStepRecurrence(SE)))
          continue;
      }
    }

    Result.push_back({&PN, UsedAsIdx || IsWrapPtr, UsedOut, IsWrap, IsCondUpd,
                      SampleUse ? SampleUse : dyn_cast<Instruction>(BackVal)});
  }
  return Result;
}

struct PreciseRemarksPass : PassInfoMixin<PreciseRemarksPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM) {
    auto &LI = FAM.getResult<LoopAnalysis>(F);
    auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
    auto &ORE = FAM.getResult<OptimizationRemarkEmitterAnalysis>(F);
    auto &LAIs = FAM.getResult<LoopAccessAnalysis>(F);
    const DataLayout &DL = F.getParent()->getDataLayout();
    SourceSnippetCache SrcCache;
    SmallSet<std::string, 16> SeenDepKeys;

    for (Loop *L : LI.getLoopsInPreorder()) {
      if (!L->isInnermost())
        continue;

      const LoopAccessInfo &LAI = LAIs.getInfo(*L);
      const auto *Deps = LAI.getDepChecker().getDependences();
      unsigned Emitted = 0;
      const unsigned MaxRemarksPerLoop = 4;

      // Track arrays involved in blocking dependences so we can suggest
      // distributing independent stores into a separate vectorizable loop.
      SmallSet<std::string, 8> DepArrays;
      if (Deps) {
        for (const Dep &D : *Deps) {
          if (Dep::isSafeForVectorization(D.Type) ==
              MemoryDepChecker::VectorizationSafetyStatus::Safe)
            continue;
          DepArrays.insert(arrayName(D.getSource(LAI)));
          DepArrays.insert(arrayName(D.getDestination(LAI)));
        }
      }
      std::string IndepStores = findIndependentStores(L, DepArrays);

      // ------------------------------------------------------------------
      // 1. Memory dependences (WAR / RAW / WAW / unknown-direction)
      // ------------------------------------------------------------------
      if (Deps) {
        for (const Dep &D : *Deps) {
          if (Emitted >= MaxRemarksPerLoop)
            break;
          if (Dep::isSafeForVectorization(D.Type) ==
              MemoryDepChecker::VectorizationSafetyStatus::Safe)
            continue;

          Instruction *Src = D.getSource(LAI);      // lexically earlier
          Instruction *Dst = D.getDestination(LAI); // lexically later

          bool DirectionKnown =
              !(D.Type == Dep::Unknown || D.Type == Dep::IndirectUnsafe);
          bool Backward =
              D.Type == Dep::Backward ||
              D.Type == Dep::BackwardVectorizable ||
              D.Type == Dep::BackwardVectorizableButPreventsForwarding;
          bool ForwardNoFwd = D.Type == Dep::ForwardButPreventsForwarding;

          // Derive TEMPORAL order from IR dependence type.
          Instruction *First = Backward ? Dst : Src;
          Instruction *Second = Backward ? Src : Dst;
          bool FirstWrites = First->mayWriteToMemory();
          bool SecondWrites = Second->mayWriteToMemory();

          std::string FirstArr = arrayName(First);
          std::string SecondArr = arrayName(Second);
          std::string FirstExpr = SrcCache.exprAt(First, FirstArr);
          std::string SecondExpr = SrcCache.exprAt(Second, SecondArr);

          unsigned FirstLine = lineOf(First);
          unsigned SecondLine = lineOf(Second);
          bool SameStatement = (FirstLine != 0 && FirstLine == SecondLine);

          const char *Kind;
          std::string Suggestion;
          if (!DirectionKnown) {
            Kind = "unknown-direction";
            Suggestion = "the compiler could not prove the distance/direction "
                         "(possible aliasing or indirect/non-affine index): "
                         "simplify the index to an affine function of 'i' or "
                         "separate the conflicting accesses into distinct loops";
          } else if (!FirstWrites && SecondWrites) {
            Kind = "write-after-read";
            Suggestion = "false (anti) dependence: copy '" + FirstExpr +
                         "' into a temporary or distribute/reorder statements "
                         "before overwriting '" + SecondExpr + "'";
          } else if (FirstWrites && !SecondWrites) {
            if (ForwardNoFwd) {
              Kind = "distributable-raw";
              std::string RWBoth = findReadAndWrittenArrays(L, DepArrays);
              Suggestion = "forward cross-statement dependence (blocks "
                           "store-to-load forwarding, NOT an irreducible "
                           "recurrence): split the store and load statements "
                           "into separate loops so each vectorizes independently";
              if (!RWBoth.empty()) {
                Suggestion += "; IMPORTANT: preserve original values of array(s) "
                              "both read and overwritten in this loop (" + RWBoth +
                              ") by copying into a temporary buffer before updating "
                              "them, or running readers before writers";
              }
            } else if (!SameStatement) {
              Kind = "read-after-write";
              Suggestion = "cross-statement flow dependence (between lines " +
                           std::to_string(FirstLine) + " and " +
                           std::to_string(SecondLine) +
                           "): try loop distribution (split independent "
                           "statements into separate loops) or reorder "
                           "statements while buffering any anti-dependent read "
                           "in a temporary; if part of a cycle, shift/peel "
                           "the producer statement";
            } else {
              Kind = "read-after-write";
              Suggestion = "true self-recurrence on '" + FirstArr +
                           "': a temporary variable will NOT remove it; "
                           "distribute any independent statements into a "
                           "separate loop, or rewrite as a blocked prefix/scan";
            }
          } else {
            Kind = "write-after-write";
            Suggestion = "output dependence on '" + FirstArr +
                         "': separate or buffer the conflicting writes so each "
                         "element is written in one iteration per loop";
          }

          if (!IndepStores.empty() && Kind != std::string("write-after-read")) {
            Suggestion += "; independent store(s) safe to split out: " + IndepStores;
          }

          // Dependence DISTANCE in elements, when SCEV proves it constant.
          std::string Dist = "not a compile-time constant";
          Value *SP = getLoadStorePointerOperand(Src);
          Value *DP = getLoadStorePointerOperand(Dst);
          if (SP && DP) {
            const SCEV *Diff = SE.getMinusSCEV(SE.getSCEV(SP), SE.getSCEV(DP));
            if (const auto *C = dyn_cast<SCEVConstant>(Diff)) {
              uint64_t Sz = DL.getTypeStoreSize(getLoadStoreType(Src));
              if (Sz)
                Dist = std::to_string(
                           std::llabs(C->getAPInt().getSExtValue()) /
                           static_cast<int64_t>(Sz)) +
                       " element(s)";
            }
          }

          // Deduplicate identical IR dependences mapped to the same source lines
          // (e.g., multi-load stencils such as Seidel-2D).
          std::string DepKey = std::string(Kind) + ":" +
                               std::to_string(FirstLine) + ":" +
                               std::to_string(SecondLine) + ":" +
                               FirstArr + ":" + SecondArr;
          if (!SeenDepKeys.insert(DepKey).second)
            continue;

          OptimizationRemarkAnalysis R(DEBUG_TYPE, "PreciseDependence", Dst);
          R << "assumed " << Kind << " dependence between "
            << (FirstWrites ? "store '" : "load '") << FirstExpr << "' ("
            << where(First) << ", earlier iteration) and "
            << (SecondWrites ? "store '" : "load '") << SecondExpr << "' ("
            << where(Second) << ", later iteration); distance: " << Dist
            << "; analysis verdict: " << verdict(D.Type)
            << "; suggestion: " << Suggestion;
          ORE.emit(R);
          ++Emitted;
        }
      }

      // If we already emitted precise dependence remarks, stop here to keep
      // the prompt focused on the primary blockers.
      if (Emitted > 0)
        continue;

      // ------------------------------------------------------------------
      // 2. Structural blockers (switch, early exit / unknown trip count)
      // ------------------------------------------------------------------
      LoopStructureInfo SI = inspectStructure(L, SE);
      Instruction *Anchor = L->getHeader()->getFirstNonPHI();
      if (SI.HasSwitch && SI.SwitchInstPtr && Emitted < MaxRemarksPerLoop) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "StructuralSwitch",
                                     SI.SwitchInstPtr);
        R << "assumed structural-switch blocker at " << where(SI.SwitchInstPtr)
          << "; analysis verdict: switch statement prevents loop "
             "vectorization; suggestion: replace the switch/goto dispatch "
             "with straight-line conditional arithmetic (ternary/if-else) or "
             "partition indices by case before vectorizing";
        ORE.emit(R);
        ++Emitted;
      }
      if (SI.HasEarlyExit && SI.ExitInstPtr && Emitted < MaxRemarksPerLoop) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "StructuralEarlyExit",
                                     SI.ExitInstPtr);
        R << "assumed early-exit blocker at " << where(SI.ExitInstPtr)
          << "; analysis verdict: multiple loop exits prevent proving a "
             "fixed trip count; suggestion: split into a search loop that "
             "finds the first exit index and a separate countable vectorizable "
             "loop operating up to that index";
        ORE.emit(R);
        ++Emitted;
      }

      // ------------------------------------------------------------------
      // 3. Non-reduction carried / live-out scalars & wrap-around indices
      //    (s123, s2251, s254, s255, s291, s292, s3112, s341, s342)
      // ------------------------------------------------------------------
      auto Carried = findCarriedScalars(L, SE);
      for (const CarriedScalarInfo &CS : Carried) {
        if (Emitted >= MaxRemarksPerLoop)
          break;
        std::string VarName = CS.PN->hasName() ? CS.PN->getName().str() : "<scalar>";
        Instruction *LocInst = CS.SampleUse ? CS.SampleUse : Anchor;
        std::string Sug;
        if (CS.UsedAsIndex) {
          Sug = "loop-carried array index '" + VarName +
                "' blocks canonical bounds/vectorization: if it wraps from the "
                "previous iteration (e.g. im1=i), peel iteration 0 and index "
                "directly as i-1 / i-2; if it increments conditionally "
                "(stream compaction), note sequential index compaction cannot "
                "vectorize directly without prefix-sum/two-pass or masking";
        } else {
          Sug = "loop-carried non-reduction scalar '" + VarName +
                "' couples iterations: compute its value directly from array "
                "indices (e.g. peel i=0 and read b[i-1]+c[i-1] instead of "
                "carrying 's' across iterations), then split independent "
                "array writes into separate loops";
        }
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "CarriedScalar", LocInst);
        R << "assumed live-out-scalar blocker involving '" << VarName << "' ("
          << where(LocInst) << "); analysis verdict: "
          << (CS.UsedAsIndex ? "data-dependent or wrap-around array index"
                             : "non-reduction scalar carried across iterations")
          << "; suggestion: " << Sug;
        ORE.emit(R);
        ++Emitted;
      }

      // ------------------------------------------------------------------
      // 3b. Ordered FP / min-max / argmin-max / last-match reductions
      //     (checked before generic LAI.getReport() so unrolled dot products
      //     like s352 are not misclassified as early-exit/bounds failures)
      // ------------------------------------------------------------------
      if (Emitted == 0 && SI.HasOrderedFPAccum && SI.FPAccumInstPtr) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "OrderedFP",
                                     SI.FPAccumInstPtr);
        std::string FPAdvice =
            SI.HasConstStepFPAccum
                ? "replace repeated constant accumulation (e.g. s += 2.0f) "
                  "with a direct closed-form expression from loop index 'i' "
                  "(e.g. 2.0f * (i + 1))"
                : "floating-point reduction requires associative reordering "
                  "(not semantics-preserving for arbitrary IEEE-754 inputs); "
                  "either allow reassociation (e.g. fast-math/reduction pragma "
                  "if tolerance permits) or use explicit multi-accumulator "
                  "unrolling / pairwise tree reduction";
        R << "assumed fp-reorder blocker at " << where(SI.FPAccumInstPtr)
          << "; analysis verdict: ordered floating-point accumulation blocks "
             "reassociation without fast-math; suggestion: " << FPAdvice;
        ORE.emit(R);
        ++Emitted;
      }
      if (Emitted == 0 && SI.HasArgMinMaxRed && SI.ArgMinMaxInstPtr) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "ArgMinMaxReduction",
                                     SI.ArgMinMaxInstPtr);
        R << "assumed fp-argminmax-reduction blocker at "
          << where(SI.ArgMinMaxInstPtr)
          << "; analysis verdict: coupled min/max value and index reduction "
             "prevents straightforward auto-vectorization; suggestion: reduce "
             "min/max lanes in parallel over fixed chunks (e.g. K=4 or 8) "
             "tracking each lane's value and index, then combine lanes in a "
             "scalar epilogue preserving tie-breaking and NaN semantics";
        ORE.emit(R);
        ++Emitted;
      }
      if (Emitted == 0 && SI.HasMinMaxRed && SI.MinMaxInstPtr) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "MinMaxReduction",
                                     SI.MinMaxInstPtr);
        R << "assumed fp-minmax-reduction blocker at "
          << where(SI.MinMaxInstPtr)
          << "; analysis verdict: ordered floating-point min/max reduction "
             "requires reassociation or explicit lane reduction under strict "
             "IEEE-754 semantics; suggestion: use explicit multi-lane min/max "
             "accumulators (e.g. K=4 or 8) combined in a scalar epilogue, "
             "preserving NaN/signed-zero behavior if required";
        ORE.emit(R);
        ++Emitted;
      }
      if (Emitted == 0 && SI.HasLastIndexRed && SI.LastIndexInstPtr) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "LastMatchIndex",
                                     SI.LastIndexInstPtr);
        R << "assumed find-last-index-reduction blocker at "
          << where(SI.LastIndexInstPtr)
          << "; analysis verdict: conditional last-match index reduction "
             "blocks default auto-vectorization; suggestion: replace with a "
             "reverse scalar scan breaking at the first match, or compute a "
             "masked max-index reduction over chunks when all valid indices "
             "exceed the initial sentinel";
        ORE.emit(R);
        ++Emitted;
      }

      // ------------------------------------------------------------------
      // 4. LoopAccessAnalysis failure report (e.g. non-affine bounds s4117,
      //    unknown trip count / early exit s482)
      // ------------------------------------------------------------------
      if (Emitted == 0 && LAI.getReport()) {
        const OptimizationRemarkAnalysis *Rep = LAI.getReport();
        std::string Msg = Rep->getMsg();
        Instruction *LocInst = Anchor;
        const char *Kind = "array-bounds";
        std::string Sug;
        // Detect non-vectorizable math/libcall instructions accurately (e.g. s451 sinf/cosf)
        // before falling back to generic array-bounds advice.
        CallBase *FoundCall = nullptr;
        for (BasicBlock *BB : L->blocks()) {
          for (Instruction &I : *BB) {
            if (auto *CB = dyn_cast<CallBase>(&I)) {
              if (!isa<IntrinsicInst>(CB) ||
                  CB->getCalledFunction() &&
                  (CB->getCalledFunction()->getName().starts_with("llvm.sin") ||
                   CB->getCalledFunction()->getName().starts_with("llvm.cos") ||
                   CB->getCalledFunction()->getName().starts_with("llvm.exp") ||
                   CB->getCalledFunction()->getName().starts_with("llvm.log") ||
                   CB->getCalledFunction()->getName().starts_with("llvm.pow"))) {
                FoundCall = CB;
                break;
              }
            }
          }
          if (FoundCall) break;
        }
        if (Msg.find("number of loop iterations") != std::string::npos) {
          Kind = "early-exit";
          Sug = "early exit / non-countable trip count prevents vectorization: "
                "split into a scalar search loop that finds the first exit "
                "index (break condition) and a countable vectorizable loop "
                "operating up to that index";
        } else if (FoundCall && Msg.find("instruction cannot be vectorized") != std::string::npos) {
          Kind = "libcall";
          LocInst = FoundCall;
          StringRef Callee = FoundCall->getCalledFunction()
                                 ? FoundCall->getCalledFunction()->getName()
                                 : StringRef("<call>");
          Sug = "math/library call '" + Callee.str() +
                "' lacks a vector ABI on this target; vectorization requires "
                "a target vector math library (e.g. libmvec/-mveclibabi) or "
                "an explicitly vectorizable polynomial approximation if tolerance permits";
        } else {
          Sug = "loop-access analysis could not analyze memory bounds/strides: "
                "simplify subscript expressions (e.g. separate non-affine or "
                "halved loads such as c[i/2] into a precomputed buffer or split "
                "the loop by parity i=0,2,... and i=1,3,...)";
        }
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "AccessAnalysis", LocInst);
        R << "assumed " << Kind << " blocker at " << where(LocInst)
          << "; analysis verdict: " << Msg << "; suggestion: " << Sug;
        ORE.emit(R);
        ++Emitted;
      }

      // ------------------------------------------------------------------
      // 5. Conditional-store / coupled-stride / FP-order blockers
      //    (only emit if we have NOT already emitted a stronger blocker AND
      //     the loop has a real structural cue that defeats the cost model)
      // ------------------------------------------------------------------
      if (Emitted == 0 && SI.HasNonUnitOrCoupledStride && SI.StrideInstPtr) {
        std::string Expr = SrcCache.exprAt(SI.StrideInstPtr, arrayName(SI.StrideInstPtr));
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "StridedAccess",
                                     SI.StrideInstPtr);
        R << "assumed cost-model-stride blocker at '" << Expr << "' ("
          << where(SI.StrideInstPtr)
          << "); analysis verdict: non-unit-stride or coupled index access "
             "increases vectorization cost; suggestion: rewrite coupled "
             "indices (j, k) explicitly as linear functions of 'i' (e.g. "
             "2*i, 2*i+1) and distribute independent writes into separate loops";
        ORE.emit(R);
        ++Emitted;
      }
      if (Emitted == 0 && SI.HasConditionalStore && SI.CondStoreInstPtr) {
        std::string Expr = SrcCache.exprAt(SI.CondStoreInstPtr, arrayName(SI.CondStoreInstPtr));
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "ConditionalStore",
                                     SI.CondStoreInstPtr);
        R << "assumed cost-model-branch blocker at '" << Expr << "' ("
          << where(SI.CondStoreInstPtr)
          << "); analysis verdict: conditional branch/store inside loop body "
             "defeats if-conversion or baseline cost model; suggestion: Clang "
             "often rejects a ternary select ('cond ? x : 0.0f') too -- for "
             "conditional FP additive updates ('a[i] += expr' under 'cond'), "
             "use IEEE-754 bit-blend masking with -0.0f so 0.0f*Inf NaN is "
             "avoided and Clang vectorizes: "
             "'float p = expr; unsigned u; __builtin_memcpy(&u,&p,4); "
             "unsigned k = -(unsigned)(cond); u = (u & k) | (0x80000000u & ~k); "
             "__builtin_memcpy(&p,&u,4); a[i] += p;' "
             "(note: quietens SNaN to QNaN); for conditional assignment "
             "('a[i] = cond ? t : f'), bit-blend 't' and 'f' bits instead; "
             "for independent statements, split them into separate loops";
        ORE.emit(R);
        ++Emitted;
      }
      if (Emitted == 0 && SI.HasMultiBlockBranch && SI.MultiBranchInstPtr) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "MultiBlockBranch",
                                     SI.MultiBranchInstPtr);
        R << "assumed cost-model-branch blocker at "
          << where(SI.MultiBranchInstPtr)
          << "; analysis verdict: multi-block control flow (if/else/goto) "
             "inside loop body increases vectorization cost; suggestion: for "
             "index-range branches ('i < mid'), split the loop into two "
             "branchless loops; for data-dependent conditional FP additive "
             "updates ('a[i] += expr' under 'cond'), use IEEE-754 bit-blend "
             "masking with -0.0f ('unsigned u; __builtin_memcpy(&u,&p,4); "
             "unsigned k = -(unsigned)(cond); u = (u & k) | (0x80000000u & ~k); "
             "__builtin_memcpy(&p,&u,4); a[i] += p;') or bit-blend 't' and 'f' "
             "bits for conditional assignment ('a[i] = cond ? t : f') instead "
             "of '0.0f * expr' (avoids 0.0f*Inf NaN; quietens SNaN)";
        ORE.emit(R);
        ++Emitted;
      }
      if (Emitted == 0 && SI.HasSelectInLoop && SI.SelectInstPtr) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "SelectBranch",
                                     SI.SelectInstPtr);
        R << "assumed cost-model-branch blocker at "
          << where(SI.SelectInstPtr)
          << "; analysis verdict: conditional select inside loop body "
             "inhibits baseline vectorization cost model; suggestion: if the "
             "condition compares loop index 'i' against a threshold (e.g. "
             "i+1 < mid), split into two separate branchless loops; otherwise "
             "for conditional FP additive updates ('a[i] += expr'), use "
             "IEEE-754 bit-blend masking with -0.0f ('__builtin_memcpy' to "
             "unsigned, '(u & k) | (0x80000000u & ~k)', copy back) instead of "
             "'0.0f * expr' (avoids 0.0f*Inf NaN; quietens SNaN)";
        ORE.emit(R);
        ++Emitted;
      }
      if (Emitted == 0 && SI.HasNonVecCall && SI.CallInstPtr) {
        OptimizationRemarkAnalysis R(DEBUG_TYPE, "Libcall", SI.CallInstPtr);
        R << "assumed libcall blocker at " << where(SI.CallInstPtr)
          << "; analysis verdict: function call inside loop prevents "
             "vectorization; suggestion: inline or replace with vectorizable "
             "arithmetic if semantically equivalent";
        ORE.emit(R);
        ++Emitted;
      }
    }

    return PreservedAnalyses::all(); // strictly diagnostics-only, IR untouched
  }

  static bool isRequired() { return true; }
};

} // namespace

// Plugin entry point: hook right before the loop vectorizer in -O3.
extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "PreciseRemarks", "0.5", [](PassBuilder &PB) {
            PB.registerVectorizerStartEPCallback(
                [](FunctionPassManager &FPM, OptimizationLevel) {
                  FPM.addPass(PreciseRemarksPass());
                });
          }};
}
