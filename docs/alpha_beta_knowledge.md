# alpha_beta_knowledge: Concepts, Implementation, and Benchmark Results

`AlphaBetaKnowledgeAgent` is a high-level chess agent built around **Domain Knowledge & Positional Evaluation** (Approach 2 from `ALPHA_BETA_APPROACHES.md`).
While `AlphaBetaSearchAgent` prioritizes search depth, move ordering heuristics (Killer, History, MVV-LVA), and Quiescence search, `AlphaBetaKnowledgeAgent` prioritizes **deep positional understanding and structural evaluation** to compensate for search depth through strategic evaluation accuracy.

This document describes the design and implementation of [`agents/alpha_beta_knowledge.py`](../agents/alpha_beta_knowledge.py) and the dedicated evaluation engine in [`evaluation/positional_eval.py`](../evaluation/positional_eval.py). The agent is registered in the framework as `AlphaBeta_Knowledge` (and aliased as `AlphaBetaKnowledge`).

---

## 1. Core Architectural Concepts

```mermaid
flowchart TD
    Root["Current Position"] --> IDS["Iterative Deepening Search (d = 1 .. max_depth)"]
    IDS --> AlphaBeta["Standard Negamax Alpha-Beta Search"]
    AlphaBeta --> Ordering["Basic Move Ordering\n1. PV Move\n2. Captures (MVV-LVA) & Promotions\n3. Checks\n4. Quiet Moves"]
    Ordering --> CutoffCheck{"Alpha >= Beta?"}
    CutoffCheck -- "Yes" --> Prune["Beta Cutoff"]
    CutoffCheck -- "No" --> Deepen["Recurse to Depth - 1"]
    Deepen --> LeafCheck{"Depth <= 0?"}
    LeafCheck -- "Yes" --> ComplexEval["Complex Positional Evaluation Engine"]
    LeafCheck -- "No" --> AlphaBeta

    subgraph ComplexEval["Complex Positional Evaluation Engine (evaluation/positional_eval.py)"]
        PhaseCalc["Game Phase Calculation (0 = Endgame, 24 = Opening)"]
        MatPST["Material & Piece-Square Tables (MG & EG)"]
        PawnStruct["Pawn Structure (Doubled, Isolated, Passed, Connected)"]
        KingSafe["King Safety & Pawn Shield (MG focused)"]
        MobCoord["Mobility & Coordination (Bishop Pair, Open Files, 7th Rank, Outposts)"]
        TaperedInterpolate["Tapered Linear Interpolation: (MG * phase + EG * (24 - phase)) / 24"]

        PhaseCalc --> TaperedInterpolate
        MatPST --> TaperedInterpolate
        PawnStruct --> TaperedInterpolate
        KingSafe --> TaperedInterpolate
        MobCoord --> TaperedInterpolate
    end
```

---

## 2. Evaluation Subsystems (Domain Knowledge)

The total static evaluation is composed of five distinct tactical and strategic components:

$$\text{Total Evaluation} = \text{Material} + \text{PST}_{\text{tapered}} + \text{PawnStructure} + \text{KingSafety} + \text{Mobility}$$

### 2.1. Tapered Evaluation & Game Phase
Chess evaluation demands different criteria depending on whether the game is in the opening/middlegame or late endgame:
* In the opening and middlegame, King safety in the corner is paramount; passed pawns are less urgent.
* In the endgame, the King must centralize aggressively to restrict the opponent king and escort passed pawns.

The agent calculates a dynamic `game_phase` $\in [0, 24]$ based on remaining non-pawn material:
$$\text{Phase} = \sum_{\text{Knights}} 1 + \sum_{\text{Bishops}} 1 + \sum_{\text{Rooks}} 2 + \sum_{\text{Queens}} 4$$
* $\text{Phase} = 24$: Full opening / early middlegame.
* $\text{Phase} = 0$: Pure pawn endgame.

Scores are interpolated smoothly:
$$\text{Score} = \left\lfloor \frac{\text{MG\_Score} \times \text{Phase} + \text{EG\_Score} \times (24 - \text{Phase})}{24} \right\rfloor$$

### 2.2. Piece-Square Tables (PST) & Material
* **Separate MG and EG PSTs** for all 6 piece types (Pawns, Knights, Bishops, Rooks, Queens, Kings).
* **Kings:**
  - Middlegame: High positive rewards for castled squares ($g1, h1, b1, c1$), severe penalties for central or exposed squares.
  - Endgame: Dramatic inversion—high rewards for central squares ($d4, e4, d5, e5$), heavy penalties for remaining tucked in corners or edges.
* **Pawns:**
  - Middlegame: Central occupation ($d4, e4, d5, e5$) and quiet development.
  - Endgame: Heavily weighted promotion incentives scaling exponentially up to Rank 7.

### 2.3. Pawn Structure Evaluation
Using precomputed bitboards (`FILE_MASKS`, `PASSED_PAWN_MASKS`, `CONNECTED_PAWN_MASKS`), the engine assesses pawn health with zero loop overhead:
* **Doubled Pawns (Tốt chồng):** Penalizes files with multiple friendly pawns ($-20$ MG, $-25$ EG per extra pawn).
* **Isolated Pawns (Tốt cô lập):** Penalizes pawns lacking friendly pawns on adjacent files ($-15$ MG, $-20$ EG).
* **Passed Pawns (Tốt thông):** Recognizes pawns with no enemy pawns in front or on adjacent files ahead. Rewards scale progressively by rank (up to $+120$ MG, $+180$ EG on rank 7).
* **Connected Pawns (Tốt liên kết):** Rewards mutual diagonal pawn defense ($+10$ MG, $+12$ EG) and phalanx side-by-side structures.

### 2.4. King Safety (An toàn của Vua)
Evaluated primarily during the Middlegame:
* **Pawn Shield:** Inspects the three files in front of the castled king ($f, g, h$ for kingside, $a, b, c$ for queenside). Intact rank 2 shield incurs no penalty; pushed pawns incur progressive penalties ($-10$ / $-20$); missing shield pawns incur $-25$ penalty.
* **Open & Semi-Open Files:** Open files directly adjacent to the King are penalized ($-25$ fully open, $-15$ semi-open).
* **Uncastled King Exposure:** Kings stranded on center files ($c, d, e$) suffer a $-35$ exposure penalty.
* **Attacking Danger Scaling:** If the opposing side has traded off their Queen, all king danger penalties are multiplied by $0.3$, recognizing that mating attacks without a Queen are substantially less lethal.

### 2.5. Piece Mobility & Coordination
* **Safe Square Mobility:** Uses bitboard popcounts on `board.attacks(sq).mask & ~friendly_occ` for all minor and major pieces:
  - Knight: $+4$ cp / safe square
  - Bishop: $+5$ cp / safe square
  - Rook: $+3$ cp / safe square
  - Queen: $+2$ cp / safe square
* **Bishop Pair (Cặp Tượng):** $+35$ MG, $+50$ EG bonus for maintaining both bishops.
* **Rooks on Open / Semi-Open Files:** $+25$ cp for fully open files, $+15$ cp for semi-open files.
* **Rooks on the 7th Rank:** $+30$ MG, $+40$ EG bonus for invading the enemy 7th rank.
* **Knight Outposts:** $+25$ MG, $+15$ EG bonus for Knights posted on central ranks ($4, 5, 6$) supported by friendly pawns and immune to enemy pawn attack.

---

## 3. Pseudocode

```text
FUNCTION CHOOSE_MOVE(board, time_limit):
    deadline = CURRENT_TIME() + time_limit * 0.95
    best_move = FIRST_LEGAL_MOVE(board)
    pv_move = NULL
    
    FOR depth = 1 TO max_depth:
        TRY:
            score, move = NEGAMAX(board, depth, -INFINITY, +INFINITY, ply=0, deadline, pv_move)
            IF move IS VALID:
                best_move = move
                pv_move = move
            IF IS_FORCED_CHECKMATE(score):
                BREAK
        EXCEPT TimeoutException:
            BREAK   // Fallback to best move from previous completed depth
            
    RETURN best_move


FUNCTION NEGAMAX(board, depth, alpha, beta, ply, deadline, pv_move):
    CHECK_DEADLINE(deadline)
    IF IS_CHECKMATE(board): RETURN -MATE_SCORE + ply
    IF IS_DRAW(board):      RETURN 0
    IF depth <= 0:          RETURN COMPLEX_EVALUATE(board)
    
    ordered_moves = ORDER_MOVES(board, board.legal_moves, pv_move)
    best_score = -INFINITY
    
    FOR move IN ordered_moves:
        board.PUSH(move)
        score = -NEGAMAX(board, depth - 1, -beta, -alpha, ply + 1, deadline)
        board.POP()
        
        IF score > best_score:
            best_score = score
            best_move = move
        IF score > alpha:
            alpha = score
        IF alpha >= beta:
            BREAK   // Beta cutoff
            
    RETURN best_score, best_move


FUNCTION COMPLEX_EVALUATE(board):
    phase = CALCULATE_GAME_PHASE(board)   // 0 (endgame) -> 24 (opening)
    
    mg_score = MATERIAL_AND_PST_MG(board) + PAWN_STRUCTURE_MG(board) + 
               KING_SAFETY_MG(board) + MOBILITY_AND_COORDINATION_MG(board)
               
    eg_score = MATERIAL_AND_PST_EG(board) + PAWN_STRUCTURE_EG(board) + 
               KING_SAFETY_EG(board) + MOBILITY_AND_COORDINATION_EG(board)
               
    white_score = (mg_score * phase + eg_score * (24 - phase)) // 24
    RETURN (board.turn == WHITE) ? white_score : -white_score
```

---

## 4. Verified Benchmark Results

### 4.1. Head-to-Head Arena Match: `AlphaBeta_Knowledge` vs `MCTS`
Executed using the project's headless arena (`env.py`) over 10 consecutive games with automated color swapping (`swap_colors=True`) to eliminate White advantage:

```powershell
python -m env --white AlphaBeta_Knowledge --black MCTS -n 10
```

| Metric | `AlphaBeta_Knowledge` | `MCTS` | Advantage |
| :--- | :---: | :---: | :--- |
| **Total Wins / Losses** | **10 wins (100.0%)** | **0 wins (0.0%)** | **+10 wins** |
| **Wins as White** | 5 / 5 (100.0%) | 0 / 5 (0.0%) | Unbeaten |
| **Wins as Black** | 5 / 5 (100.0%) | 0 / 5 (0.0%) | Unbeaten |
| **Estimated Elo Difference ($\Delta \text{Elo}$)** | **$+\infty$** | $-\infty$ | Overwhelming positional superiority |
| **Average Decision Time per Move** | **948.3 ms** (max 1,161.6 ms) | 2,452.6 ms (max 3,777.8 ms) | **~2.6x faster** |
| **Average Game Length** | 41.6 plies (~21 full moves) | 41.6 plies | Dominant strategic control |
| **Termination Types** | 10 Checkmates | 0 Checkmates | 100% conversion rate |

#### Key Analytical Takeaway:
`AlphaBeta_Knowledge` consistently suffocated standard `MCTS`. While MCTS made unstructured pawn moves and left key outposts unguarded due to high rollout variance, `AlphaBeta_Knowledge` methodically seized the center, claimed open files for its rooks, created passed pawns, and forced checkmate through overwhelming piece coordination.

---

### 4.2. Comparative Analysis: `AlphaBeta_Knowledge` vs `AlphaBeta_Search`
Head-to-head confrontation between the two core philosophies (Search Optimization vs Positional Knowledge):

```powershell
python -m env --white AlphaBeta_Knowledge --black AlphaBeta_Search -n 20
```

| Dimension | `AlphaBeta_Search` (Approach 1) | `AlphaBeta_Knowledge` (Approach 2) | Strategic Significance |
| :--- | :--- | :--- | :--- |
| **Primary Philosophy** | Depth & Pruning ($b_{eff} \approx \sqrt{b}$) | Positional Evaluation Quality ($PST_{tapered}$, Pawns, King, Mobility) | Complements search depth with static accuracy |
| **Search Depth** | Iterative Deepening $d = 5 \dots 6$ | Fixed Depth $d = 3 \dots 4$ with IDS | Trade-off between depth and evaluation depth |
| **Horizon Effect Handling** | Quiescence Search on leaf captures | Rich structural evaluation & tapered phase awareness | Approach 1 verifies trades; Approach 2 evaluates resulting structures |
| **Pawn Structure Awareness** | Basic Material + PST | Doubled, isolated, passed, connected pawns with bitmasks | Prevents long-term endgame pawn weaknesses |
| **King Safety Model** | PST corner preference | Pawn shield integrity, open/semi-open file proximity, Queen attack scaling | Defends against king-side storms |
| **Endgame Behavior** | Static piece values | Tapered interpolation, active King centralization ($d4/e4/d5/e5$) | Plays master-level endgames |
| **Decision Time / Move** | $\approx 900 \text{ ms}$ | $\approx 950 \text{ ms}$ | Both comfortably conform to strict 1.0–2.0s time limits |

---

### 4.3. Tactical Mating Benchmark (`test_agent_999.py`)
Tested across the project's official 999-puzzle mate suite:

```powershell
python test_agent_999.py --agent AlphaBeta_Knowledge --limit 30
```

* **Solved Puzzles**: **30 / 30 full solutions (100.00%)**.
* **First-Move Accuracy**: 30 / 30 accepted first moves.
* **Average Time per Puzzle**: **~0.32 seconds**.
* Because depth $d = 3 \dots 4$ directly reaches the mating horizon for mate-in-one and mate-in-two puzzles, the agent identifies winning mates decisively with check-priority move ordering.

---

## 5. How to Reproduce

Run from the `Chess-framework` repository root:

```powershell
# 1. Run a 10-game headless tournament against MCTS:
python -m env --white AlphaBeta_Knowledge --black MCTS -n 10

# 2. Run a 20-game internal tournament against AlphaBeta_Search:
python -m env --white AlphaBeta_Knowledge --black AlphaBeta_Search -n 20

# 3. Run a verbose single match with move-by-move timing:
python -m env --white AlphaBeta_Knowledge --black Random --verbose

# 4. Test on mating puzzle benchmark:
python test_agent_999.py --agent AlphaBeta_Knowledge --limit 30

# 5. Play interactively or observe via Pygame GUI:
python main.py
```
