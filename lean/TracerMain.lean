import Lean

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Elab.Tactic

namespace TacticTracer

structure TheoremSpec where
  shortName : String
  tactics   : Array String
  deriving Repr

structure ModuleSpec where
  modName   : Name
  relPath   : System.FilePath
  timestamp : String
  split     : String
  theorems  : Array TheoremSpec
  deriving Repr

def moduleFiles : Array (Name × System.FilePath) := #[
  (`TacticBench.Foundations,     "TacticBench/Foundations.lean"),
  (`TacticBench.NatArith,        "TacticBench/NatArith.lean"),
  (`TacticBench.ListTheory,      "TacticBench/ListTheory.lean"),
  (`TacticBench.AlgebraCore,     "TacticBench/AlgebraCore.lean"),
  (`TacticBench.OrderNumber,     "TacticBench/OrderNumber.lean"),
  (`TacticBench.HeldoutFrontier, "TacticBench/HeldoutFrontier.lean")
]

def trimStr (s : String) : String :=
  let cs := s.toList.dropWhile Char.isWhitespace
  let rev := cs.reverse.dropWhile Char.isWhitespace
  String.ofList rev.reverse

def parseHeaderTag (lines : Array String) (prefixTag : String) (defaultVal : String) : String := Id.run do
  for line in lines do
    let s := trimStr line
    if s.startsWith prefixTag then
      return trimStr (String.ofList (s.toList.drop prefixTag.length))
  return defaultVal

def extractBinderNames (afterName : String) : Array String := Id.run do
  let mut names : Array String := #[]
  let mut depth : Nat := 0
  let mut inGroup : Bool := false
  let mut buf : List Char := []
  for c in afterName.toList do
    if depth == 0 then
      if c == ':' then
        break
      else if c == '(' || c == '{' then
        depth := 1
        inGroup := true
        buf := []
      else if c == '[' then
        depth := 1
        inGroup := false
        buf := []
    else
      if c == '(' || c == '{' || c == '[' then
        depth := depth + 1
        if inGroup then buf := buf ++ [c]
      else if c == ')' || c == '}' || c == ']' then
        depth := depth - 1
        if depth == 0 then
          if inGroup then
            let grp := String.ofList buf
            let lhs := (grp.splitOn ":").headD ""
            for tok in lhs.splitOn " " do
              let t := trimStr tok
              if !t.isEmpty && t != "_" then
                names := names.push t
          inGroup := false
          buf := []
        else
          if inGroup then buf := buf ++ [c]
      else
        if inGroup then buf := buf ++ [c]
  return names

def parseModuleSource (modName : Name) (relPath : System.FilePath) (content : String) : ModuleSpec := Id.run do
  let lines := (content.splitOn "\n").toArray.map (fun l => l.replace "\r" "")
  let timestamp := parseHeaderTag lines "-- MODULE_TIMESTAMP:" "2025-01-01"
  let split := parseHeaderTag lines "-- SPLIT:" "train"
  let mut theorems : Array TheoremSpec := #[]
  let mut i : Nat := 0
  while _h : i < lines.size do
    let line := lines[i]
    let trimmed := trimStr line
    if trimmed.startsWith "theorem " && trimmed.endsWith ":= by" then
      let rest := trimStr (String.ofList (trimmed.toList.drop "theorem ".length))
      let parts := rest.splitOn " "
      let shortName := parts.headD "unknown"
      let afterName := trimStr (String.ofList (rest.toList.drop shortName.length))
      let binderNames := extractBinderNames afterName
      let mut tacs : Array String := #[]
      if !binderNames.isEmpty then
        tacs := tacs.push ("intro " ++ String.intercalate " " binderNames.toList)
      i := i + 1
      while _h2 : i < lines.size do
        let l2 := lines[i]
        let t2 := trimStr l2
        if t2.isEmpty then
          break
        if t2.startsWith "theorem " || t2.startsWith "def " || t2.startsWith "end " then
          i := i - 1
          break
        if !t2.startsWith "--" then
          tacs := tacs.push t2
        i := i + 1
      theorems := theorems.push { shortName := shortName, tactics := tacs }
    i := i + 1
  return { modName, relPath, timestamp, split, theorems }

def parseTacticSeqStr (env : Environment) (tacStr : String) : Except String Syntax :=
  let wrapped := "by\n  " ++ tacStr
  match Parser.runParserCategory env `term wrapped "<tracer>" with
  | .ok stx =>
      if stx.getKind == ``Lean.Parser.Term.byTactic then
        .ok stx[1]
      else
        .error s!"Unexpected tactic AST kind {stx.getKind} for: {tacStr}"
  | .error err => .error err

def formatGoals (goals : List MVarId) : MetaM String := do
  if goals.isEmpty then
    return "no goals"
  let mut parts : Array String := #[]
  for g in goals do
    let fmt ← Meta.ppGoal g
    parts := parts.push fmt.pretty
  return String.intercalate "\n\n" parts.toList

def runCore (env : Environment) (currNs : Name) (openNs : Array Name) (x : CoreM α) : IO (Except String α) := do
  let initHB ← IO.getNumHeartbeats
  let ctx : Core.Context := {
    fileName := "<tracer>"
    fileMap := FileMap.ofString ""
    initHeartbeats := initHB
    maxHeartbeats := 400000000
    currNamespace := currNs
    openDecls := openNs.toList.map (fun ns => OpenDecl.simple ns [])
  }
  let state : Core.State := { env := env }
  try
    let (res, _) ← x.toIO ctx state
    return .ok res
  catch e =>
    return .error e.toString

structure TraceStep where
  stepIdx          : Nat
  goalBefore       : String
  tactic           : String
  goalAfter        : String
  goalsBeforeCount : Nat
  goalsAfterCount  : Nat

def traceTheorem (env : Environment) (modName : Name) (openNs : Array Name) (fullName : Name) (tactics : Array String) :
    IO (String × Array TraceStep × Array String × Array String × Bool) := do
  let res ← runCore env modName openNs do
    let some cinfo := env.find? fullName
      | throwError "Constant not found in environment: {fullName}"
    let targetType := cinfo.type
    let proofVal? := cinfo.value?
    let axioms ← collectAxioms fullName
    let axiomStrs := axioms.map (·.toString)
    let premStrs : Array String := match proofVal? with
      | some v =>
          let raw := v.getUsedConstants
          let filtered := raw.filter (fun c => c != fullName && !c.isInternal)
          filtered.map (·.toString)
      | none => #[]
    let mut tacStxs : Array Syntax := #[]
    for tacStr in tactics do
      match parseTacticSeqStr env tacStr with
      | .ok stx => tacStxs := tacStxs.push stx
      | .error err => throwError "Tactic parse failed ({tacStr}): {err}"

    let (stmtPP, steps, remaining) ← (Meta.MetaM.run' do
      let stmtFmt ← Meta.ppExpr targetType
      let mvar ← Meta.mkFreshExprSyntheticOpaqueMVar targetType
      let stepsRef ← IO.mkRef (#[] : Array TraceStep)
      let termCtx : Term.Context := { errToSorry := false }
      let remaining ← (Term.TermElabM.run' (ctx := termCtx) do
        Tactic.run mvar.mvarId! do
          let mut idx : Nat := 0
          for (tacStr, tacStx) in tactics.zip tacStxs do
            let gBefore ← Tactic.getGoals
            let beforeStr : String ← liftM (formatGoals gBefore)
            Tactic.evalTactic tacStx
            let gAfter ← Tactic.getGoals
            let afterStr : String ← liftM (formatGoals gAfter)
            stepsRef.modify (·.push {
              stepIdx := idx
              goalBefore := beforeStr
              tactic := tacStr
              goalAfter := afterStr
              goalsBeforeCount := gBefore.length
              goalsAfterCount := gAfter.length
            })
            idx := idx + 1
      )
      let steps ← stepsRef.get
      return (stmtFmt.pretty, steps, remaining)
    )
    return (stmtPP, steps, premStrs, axiomStrs, remaining.isEmpty)
  match res with
  | .ok v => return v
  | .error e => throw <| IO.userError s!"Trace failed on {fullName}: {e}"

def dedupStrings (xs : Array String) : Array String := Id.run do
  let mut out : Array String := #[]
  for x in xs do
    if !out.contains x then
      out := out.push x
  return out

def stepToJson (s : TraceStep) : Json :=
  Json.mkObj [
    ("step_idx", Json.num s.stepIdx),
    ("goal_before", Json.str s.goalBefore),
    ("tactic", Json.str s.tactic),
    ("goal_after", Json.str s.goalAfter),
    ("goals_before_count", Json.num s.goalsBeforeCount),
    ("goals_after_count", Json.num s.goalsAfterCount)
  ]

end TacticTracer

unsafe def main (args : List String) : IO UInt32 := do
  let outCorpusPath : System.FilePath :=
    match args with
    | p :: _ => p
    | [] => "../data/traced_corpus.jsonl"
  let outPremisesPath : System.FilePath :=
    match args with
    | _ :: p :: _ => p
    | _ => "../data/premise_catalog.jsonl"

  Lean.initSearchPath (← Lean.findSysroot)
  Lean.enableInitializersExecution
  let env ← Lean.importModules #[{ module := `TacticBench }] {} (trustLevel := 0) (loadExts := true)

  let mut corpusLines : Array String := #[]
  let mut premiseLines : Array String := #[]
  let mut totalTheorems : Nat := 0
  let mut totalSteps : Nat := 0

  let allBenchNamespaces : Array Name := #[
    `TacticBench.Foundations,
    `TacticBench.NatArith,
    `TacticBench.ListTheory,
    `TacticBench.AlgebraCore,
    `TacticBench.OrderNumber,
    `TacticBench.HeldoutFrontier
  ]

  for (modName, relPath) in TacticTracer.moduleFiles do
    let content ← IO.FS.readFile relPath
    let spec := TacticTracer.parseModuleSource modName relPath content
    let mut orderInMod : Nat := 0
    for thm in spec.theorems do
      let fullName := modName ++ thm.shortName.toName
      let (stmtPP, steps, premsRaw, axioms, solved) ←
        TacticTracer.traceTheorem env modName allBenchNamespaces fullName thm.tactics
      if !solved then
        throw <| IO.userError s!"Replay did not close goals for {fullName}"
      let prems := TacticTracer.dedupStrings premsRaw
      let thmJson := Lean.Json.mkObj [
        ("full_name", Lean.Json.str fullName.toString),
        ("short_name", Lean.Json.str thm.shortName),
        ("module", Lean.Json.str modName.toString),
        ("timestamp", Lean.Json.str spec.timestamp),
        ("split", Lean.Json.str spec.split),
        ("order_in_module", Lean.Json.num orderInMod),
        ("statement_pp", Lean.Json.str stmtPP),
        ("tactics", Lean.Json.arr (thm.tactics.map Lean.Json.str)),
        ("steps", Lean.Json.arr (steps.map TacticTracer.stepToJson)),
        ("kernel_premises", Lean.Json.arr (prems.map Lean.Json.str)),
        ("axioms", Lean.Json.arr (axioms.map Lean.Json.str))
      ]
      corpusLines := corpusLines.push thmJson.compress

      let premJson := Lean.Json.mkObj [
        ("full_name", Lean.Json.str fullName.toString),
        ("short_name", Lean.Json.str thm.shortName),
        ("module", Lean.Json.str modName.toString),
        ("timestamp", Lean.Json.str spec.timestamp),
        ("split", Lean.Json.str spec.split),
        ("order_in_module", Lean.Json.num orderInMod),
        ("statement_pp", Lean.Json.str stmtPP),
        ("kind", Lean.Json.str "theorem")
      ]
      premiseLines := premiseLines.push premJson.compress

      orderInMod := orderInMod + 1
      totalTheorems := totalTheorems + 1
      totalSteps := totalSteps + steps.size

  if let some p := outCorpusPath.parent then
    IO.FS.createDirAll p
  if let some p := outPremisesPath.parent then
    IO.FS.createDirAll p

  IO.FS.writeFile outCorpusPath (String.intercalate "\n" corpusLines.toList ++ "\n")
  IO.FS.writeFile outPremisesPath (String.intercalate "\n" premiseLines.toList ++ "\n")
  IO.println s!"[trace_corpus] Traced {totalTheorems} theorems and {totalSteps} tactic transitions."
  return 0
