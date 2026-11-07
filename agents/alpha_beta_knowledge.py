"""
Alpha-Beta Pruning Agent (Domain Knowledge & Positional Evaluation Approach).

Key characteristics of this agent (Approach 2):
1. Rich Positional Evaluation function (Complex Evaluator):
   - Tapered Evaluation interpolating between Middlegame (MG) and Endgame (EG) based on game phase.
   - Comprehensive Piece-Square Tables (PST) for all pieces across MG and EG.
   - Detailed Pawn Structure evaluation:
     * Doubled Pawns penalty
     * Isolated Pawns penalty
     * Passed Pawns progressive rank rewards
     * Connected Pawns / Phalanx bonus
   - King Safety evaluation:
     * Pawn shield integrity in castled positions
     * Open and semi-open files near King
     * Uncastled center King exposure penalty
     * Scaled danger based on opponent Queen presence
   - Piece Mobility & Coordination:
     * Safe square mobility for Knights, Bishops, Rooks, Queens
     * Bishop Pair bonus
     * Rooks on open and semi-open files
     * Rooks on the 7th rank
     * Knight outposts protected by pawns
2. Standard Alpha-Beta Negamax Search:
   - Fixed depth search (default d = 3 or 4) with Iterative Deepening for time control.
   - Basic tactical move ordering (captures & promotions first, checks, quiet moves)
     to achieve effective pruning while keeping the search logic transparent and focused
     on demonstrating positional mastery.
"""

import time
import chess
from .agent import Agent
from evaluation.positional_eval import evaluate_board, evaluate_breakdown, PIECE_VALUES_MG

MATE_SCORE = 100_000
INFINITY = 1_000_000


class AlphaBetaKnowledgeAgent(Agent):
    """
    Agent cờ vua Hướng 2: Domain Knowledge & Positional Evaluation.
    Tập trung vào sự chính xác của hàm lượng giá thế trận (Tapered Eval, Cấu trúc tốt,
    An toàn của vua, Độ cơ động và phối hợp quân) kết hợp Alpha-Beta Negamax tiêu chuẩn.
    """
    name = "AlphaBeta_Knowledge"

    def __init__(self, depth: int = 4, default_time: float = 2.0):
        self.depth = depth
        self.default_time = default_time

        # Thống kê đo đạc hiệu năng
        self.nodes_visited = 0
        self.last_info = {}

    def on_game_start(self, color):
        self.nodes_visited = 0
        self.last_info.clear()

    def on_game_end(self, result):
        pass

    def close(self):
        pass

    # --------------------------------------------------------------------------
    # SẮP XẾP NƯỚC ĐI CƠ BẢN (BASIC MOVE ORDERING)
    # --------------------------------------------------------------------------
    def _score_move(self, board: chess.Board, move: chess.Move, pv_move: chess.Move | None = None) -> int:
        """
        Sắp xếp nước đi cơ bản:
        1. Nước PV từ vòng Iterative Deepening trước.
        2. Nước bắt quân theo MVV-LVA và phong cấp.
        3. Nước chiếu vua.
        4. Các nước đi bình thường khác.
        """
        if pv_move and move == pv_move:
            return 10_000_000

        # Bắt quân (MVV-LVA)
        if board.is_capture(move):
            attacker = board.piece_at(move.from_square)
            attacker_val = PIECE_VALUES_MG[attacker.piece_type] if attacker else 100

            victim = board.piece_at(move.to_square)
            if victim:
                victim_val = PIECE_VALUES_MG[victim.piece_type]
            elif board.is_en_passant(move):
                victim_val = PIECE_VALUES_MG[chess.PAWN]
            else:
                victim_val = 100

            promo_bonus = PIECE_VALUES_MG[move.promotion] if move.promotion else 0
            return 1_000_000 + (victim_val * 10 - attacker_val) + promo_bonus

        # Phong cấp không bắt quân
        if move.promotion:
            return 900_000 + PIECE_VALUES_MG[move.promotion]

        # Nước chiếu vua
        if board.gives_check(move):
            return 500_000

        return 0

    def _order_moves(self, board: chess.Board, moves, pv_move: chess.Move | None = None):
        """Sắp xếp các nước đi hợp lệ theo điểm ưu tiên."""
        return sorted(moves, key=lambda m: self._score_move(board, m, pv_move), reverse=True)

    # --------------------------------------------------------------------------
    # THUẬT TOÁN NEGAMAX ALPHA-BETA TIÊU CHUẨN (STANDARD ALPHA-BETA)
    # --------------------------------------------------------------------------
    def _negamax(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int,
                 deadline: float | None, pv_move: chess.Move | None = None) -> tuple[int, chess.Move | None]:
        self.nodes_visited += 1

        if deadline and time.perf_counter() >= deadline:
            raise TimeoutError()

        # Kiểm tra kết thúc ván
        if board.is_checkmate():
            return -MATE_SCORE + ply, None

        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0, None

        # Chạm đáy độ sâu -> lượng giá thế trận toàn diện (Complex Evaluation)
        if depth <= 0:
            return evaluate_board(board), None

        ordered_moves = self._order_moves(board, board.legal_moves, pv_move)
        if not ordered_moves:
            if board.is_check():
                return -MATE_SCORE + ply, None
            return 0, None

        best_score = -INFINITY
        best_move = ordered_moves[0]

        for move in ordered_moves:
            board.push(move)
            try:
                score, _ = self._negamax(board, depth - 1, -beta, -alpha, ply + 1, deadline)
                score = -score
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score

            if alpha >= beta:
                break  # Beta cutoff

        return best_score, best_move

    # --------------------------------------------------------------------------
    # CHỌN NƯỚC ĐI CHÍNH (CHOOSE MOVE VỚI TIME CONTROL & ITERATIVE DEEPENING)
    # --------------------------------------------------------------------------
    def choose_move(self, board: chess.Board, time_limit: float | None = None) -> chess.Move:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None
        if len(legal_moves) == 1:
            return legal_moves[0]

        start_time = time.perf_counter()
        effective_time = time_limit if time_limit is not None else self.default_time
        deadline = start_time + effective_time * 0.95 if effective_time else None

        self.nodes_visited = 0
        best_move_overall = legal_moves[0]
        best_score_overall = 0
        completed_depth = 0
        pv_move = None

        # Iterative Deepening lên tới self.depth
        for current_depth in range(1, self.depth + 1):
            try:
                score, move = self._negamax(
                    board=board,
                    depth=current_depth,
                    alpha=-INFINITY,
                    beta=INFINITY,
                    ply=0,
                    deadline=deadline,
                    pv_move=pv_move
                )
                if move:
                    best_move_overall = move
                    pv_move = move
                    best_score_overall = score
                    completed_depth = current_depth

                # Nếu phát hiện chiếu hết cưỡng bức, kết thúc tìm kiếm sớm
                if score >= MATE_SCORE - 100 or score <= -MATE_SCORE + 100:
                    break

            except TimeoutError:
                # Khi hết thời gian, giữ kết quả tốt nhất từ độ sâu đã hoàn thành trước đó
                break

        elapsed = time.perf_counter() - start_time
        nps = int(self.nodes_visited / elapsed) if elapsed > 0 else 0
        b_eff = (self.nodes_visited ** (1.0 / max(1, completed_depth))) if self.nodes_visited > 0 else 0.0

        self.last_info = {
            "depth": completed_depth,
            "nodes": self.nodes_visited,
            "time": elapsed,
            "nps": nps,
            "b_eff": round(b_eff, 2),
            "score": best_score_overall,
            "eval_breakdown": evaluate_breakdown(board),
        }

        return best_move_overall
