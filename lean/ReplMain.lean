import Lean

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Elab.Tactic

namespace TacticRepl

abbrev EnvCache := IO.Ref (Array (String × Environment))

def standardAxioms : Array Name := #[
  `propext,
  `Classical.choice,
  `Quot.sound
]

def loadEnvForImports (cache : EnvCache) (modStrs : Array String) : IO Environment := do
  let key := String.intercalate "," modStrs.toList
  let entries ← cache.get
  for (k, env) in entries do
    if k == key then
      return env
  let imports := modStrs.map (fun s => { module := s.toName : Import })
  let env ← importModules imports {} (trustLevel := 0) (loadExts := true)
  cache.modify (·.push (key, env))
  return env

def runCore (env : Environment) (openNs : Array String) (x : CoreM α) : IO (Except String α) := do
  let initHB ← IO.getNumHeartbeats
  let ctx : Core.Context := {
    fileName := "<repl>"
    fileMap := FileMap.ofString ""
    initHeartbeats := initHB
    maxHeartbeats := 25000000
    openDecls := openNs.toList.filterMap (fun s =>
      if s.startsWith "TacticBench." then some (OpenDecl.simple s.toName []) else none)
  }
  let state : Core.State := { env := env }
  try
    let (res, _) ← x.toIO ctx state
    return .ok res
  catch e =>
    return .error e.toString

def formatGoals (goals : List MVarId) : MetaM String := do
  if goals.isEmpty then
    return "no goals"
  let mut parts : Array String := #[]
  for g in goals do
    let fmt ← Meta.ppGoal g
    parts := parts.push fmt.pretty
  return String.intercalate "\n\n" parts.toList

def parseExprType (env : Environment) (stmt : String) : TermElabM Expr := do
  match Parser.runParserCategory env `term stmt "<repl-stmt>" with
  | .error err => throwError "Statement parse error: {err}"
  | .ok stx =>
      let ty ← Term.elabType stx
      Term.synthesizeSyntheticMVarsNoPostponing
      instantiateMVars ty

def trimStr (s : String) : String :=
  let cs := s.toList.dropWhile Char.isWhitespace
  let rev := cs.reverse.dropWhile Char.isWhitespace
  String.ofList rev.reverse

def checkForbidden (used : Array String) (forbidden : Array String) : Array String := Id.run do
  let mut hits : Array String := #[]
  for u in used do
    if forbidden.contains u then
      if !hits.contains u then
        hits := hits.push u
    else
      for f in forbidden do
        if f.endsWith ".*" then
          let pfx := String.ofList f.toList.dropLast
          if u.startsWith pfx && !hits.contains u then
            hits := hits.push u
  return hits

def dedupStrings (xs : Array String) : Array String := Id.run do
  let mut out : Array String := #[]
  for x in xs do
    if !out.contains x then
      out := out.push x
  return out

def onlyStandardAxioms (axioms : Array Name) : Bool :=
  axioms.all (fun a => standardAxioms.contains a)

def parseTacticSeqStr (env : Environment) (tacStr : String) : Except String Syntax :=
  let wrapped := "by\n  " ++ tacStr
  match Parser.runParserCategory env `term wrapped "<repl-tactic>" with
  | .ok stx =>
      if stx.getKind == ``Lean.Parser.Term.byTactic then
        .ok stx[1]
      else
        .error s!"Unexpected tactic AST kind {stx.getKind} for: {tacStr}"
  | .error err => .error err

def runTacticSequence (env : Environment) (openNs : Array String) (stmtStr : String) (tactics : Array String)
    (forbidden : Array String) : IO Json := do
  let res ← runCore env openNs do
    let mut tacStxs : Array Syntax := #[]
    for tacStr in tactics do
      match parseTacticSeqStr env tacStr with
      | .ok stx => tacStxs := tacStxs.push stx
      | .error err => throwError "Tactic syntax error ({tacStr}): {err}"

    let termCtx : Term.Context := { errToSorry := false }
    let (targetType, remaining, goalsStr, proofExpr) ← (Meta.MetaM.run' do
      Term.TermElabM.run' (ctx := termCtx) do
        let ty ← parseExprType env stmtStr
        let mvar ← Meta.mkFreshExprSyntheticOpaqueMVar ty
        let rem ← Tactic.run mvar.mvarId! do
          for tacStx in tacStxs do
            Tactic.evalTactic tacStx
        let gStr : String ← liftM (formatGoals rem)
        let pf ← instantiateMVars (mkMVar mvar.mvarId!)
        return (ty, rem, gStr, pf)
    )

    if !remaining.isEmpty then
      let used := dedupStrings ((proofExpr.getUsedConstants.filter (fun c => !c.isInternal)).map (·.toString))
      let hits := checkForbidden used forbidden
      return Json.mkObj [
        ("ok", Json.bool true),
        ("solved", Json.bool false),
        ("goals_pp", Json.str goalsStr),
        ("goals_count", Json.num remaining.length),
        ("proof_valid", Json.bool false),
        ("provenance_ok", Json.bool hits.isEmpty),
        ("forbidden_used", Json.arr (hits.map Json.str)),
        ("premises_used", Json.arr (used.map Json.str)),
        ("axioms", Json.arr #[]),
        ("error", Json.null)
      ]

    if proofExpr.hasExprMVar then
      throwError "Residual metavariables remain in proof term"

    let used := dedupStrings ((proofExpr.getUsedConstants.filter (fun c => !c.isInternal)).map (·.toString))
    let hits := checkForbidden used forbidden
    let tmpName : Name := `_repl_checked_thm
    let lvlParams := (collectLevelParams {} targetType).params.toList
    addDecl <| Declaration.thmDecl {
      name := tmpName
      levelParams := lvlParams
      type := targetType
      value := proofExpr
    }
    let axioms ← collectAxioms tmpName
    let validAxioms := onlyStandardAxioms axioms
    let noSorry := !axioms.contains ``sorryAx && !used.contains "sorryAx"
    let proofValid := validAxioms && noSorry
    return Json.mkObj [
      ("ok", Json.bool true),
      ("solved", Json.bool true),
      ("goals_pp", Json.str "no goals"),
      ("goals_count", Json.num 0),
      ("proof_valid", Json.bool proofValid),
      ("provenance_ok", Json.bool hits.isEmpty),
      ("forbidden_used", Json.arr (hits.map Json.str)),
      ("premises_used", Json.arr (used.map Json.str)),
      ("axioms", Json.arr (axioms.map (fun a => Json.str a.toString))),
      ("error", Json.null)
    ]

  match res with
  | .ok j => return j
  | .error e =>
      return Json.mkObj [
        ("ok", Json.bool false),
        ("solved", Json.bool false),
        ("goals_pp", Json.str ""),
        ("goals_count", Json.num 1),
        ("proof_valid", Json.bool false),
        ("provenance_ok", Json.bool true),
        ("forbidden_used", Json.arr #[]),
        ("premises_used", Json.arr #[]),
        ("axioms", Json.arr #[]),
        ("error", Json.str e)
      ]

def runReplayVerify (env : Environment) (openNs : Array String) (targetStmt : String) (candidateStmt : String)
    (tactics : Array String) (forbidden : Array String) : IO Json := do
  -- 1. Separately verify statement correctness via Meta.isDefEq
  let stmtRes ← runCore env openNs do
    let termCtx : Term.Context := { errToSorry := false }
    Meta.MetaM.run' do
      Term.TermElabM.run' (ctx := termCtx) do
        let t1 ← parseExprType env targetStmt
        let t2 ← parseExprType env candidateStmt
        Meta.isDefEq t1 t2
  let (stmtCorrect, stmtErr) :=
    match stmtRes with
    | .ok b => (b, (none : Option String))
    | .error e => (false, some e)

  -- 2. Kernel-check the proof against the candidate statement + axiom/provenance audit
  let pfJson ← runTacticSequence env openNs candidateStmt tactics forbidden
  let solved := (pfJson.getObjValAs? Bool "solved").toOption.getD false
  let proofValid := (pfJson.getObjValAs? Bool "proof_valid").toOption.getD false
  let provOk := (pfJson.getObjValAs? Bool "provenance_ok").toOption.getD false
  let axioms := (pfJson.getObjVal? "axioms").toOption.getD (Json.arr #[])
  let prems := (pfJson.getObjVal? "premises_used").toOption.getD (Json.arr #[])
  let forb := (pfJson.getObjVal? "forbidden_used").toOption.getD (Json.arr #[])
  let pfErr := (pfJson.getObjValAs? String "error").toOption
  let finalErr : Json :=
    match stmtErr, pfErr with
    | some se, _ => Json.str se
    | none, some pe => Json.str pe
    | none, none => Json.null

  let fullyVerified := stmtCorrect && solved && proofValid && provOk
  return Json.mkObj [
    ("ok", Json.bool true),
    ("statement_correct", Json.bool stmtCorrect),
    ("solved", Json.bool solved),
    ("proof_valid", Json.bool proofValid),
    ("provenance_ok", Json.bool provOk),
    ("fully_verified", Json.bool fullyVerified),
    ("axioms", axioms),
    ("premises_used", prems),
    ("forbidden_used", forb),
    ("error", finalErr)
  ]

def getStrArray (j : Json) (field : String) : Array String :=
  match j.getObjVal? field with
  | .ok (.arr xs) => xs.filterMap (fun x => x.getStr?.toOption)
  | _ => #[]

def handleRequest (cache : EnvCache) (line : String) : IO Json := do
  let j ← match Json.parse line with
    | .ok v => pure v
    | .error err =>
        return Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"Invalid JSON: {err}")]
  let cmd := (j.getObjValAs? String "cmd").toOption.getD ""
  if cmd == "ping" then
    return Json.mkObj [("ok", Json.bool true), ("lean_version", Json.str Lean.versionString)]
  else if cmd == "step" then
    let imports := getStrArray j "imports"
    let stmt := (j.getObjValAs? String "statement").toOption.getD ""
    let tactics := getStrArray j "tactics"
    let forbidden := getStrArray j "forbidden_names"
    let env ← loadEnvForImports cache imports
    runTacticSequence env imports stmt tactics forbidden
  else if cmd == "replay_verify" then
    let imports := getStrArray j "imports"
    let targetStmt := (j.getObjValAs? String "target_statement").toOption.getD ""
    let candStmt := (j.getObjValAs? String "candidate_statement").toOption.getD targetStmt
    let tactics := getStrArray j "tactics"
    let forbidden := getStrArray j "forbidden_names"
    let env ← loadEnvForImports cache imports
    runReplayVerify env imports targetStmt candStmt tactics forbidden
  else
    return Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"Unknown command: {cmd}")]

end TacticRepl

unsafe def main : IO UInt32 := do
  Lean.initSearchPath (← Lean.findSysroot)
  Lean.enableInitializersExecution
  let cache ← IO.mkRef (#[] : Array (String × Environment))
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat do
    let line ← stdin.getLine
    if line.isEmpty then
      break
    let trimmed := TacticRepl.trimStr line
    if !trimmed.isEmpty then
      let resp ←
        try
          TacticRepl.handleRequest cache trimmed
        catch e =>
          pure (Lean.Json.mkObj [("ok", Lean.Json.bool false), ("error", Lean.Json.str e.toString)])
      stdout.putStrLn resp.compress
      stdout.flush
  return 0
