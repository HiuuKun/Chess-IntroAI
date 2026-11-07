"""
Domain Knowledge & Positional Evaluation Module for Chess.

Implements Approach 2 (Domain Knowledge & Positional Evaluation):
1. Advanced Piece-Square Tables (PST) with Tapered Evaluation (Middlegame vs Endgame).
2. Pawn Structure Evaluation using precomputed bitboards:
   - Doubled Pawns
   - Isolated Pawns
   - Passed Pawns (progressive rank scaling)
   - Connected Pawns
3. King Safety Evaluation:
   - Castling & Pawn Shield (f, g, h or a, b, c)
   - Open and semi-open files adjacent to King
   - Center king exposure penalty
   - Attacking weight scaling based on opponent Queen presence
4. Piece Mobility & Coordination:
   - Safe square mobility for Knights, Bishops, Rooks, Queens (via bitboard popcounts)
   - Bishop Pair bonus
   - Rooks on open and semi-open files
   - Rooks on the 7th rank
   - Knight outposts protected by friendly pawns
"""

import chess

# ==============================================================================
# 1. HẰNG SỐ ĐỊNH GIÁ VẬT CHẤT (CENTIPAWNS: MIDDLEGAME & ENDGAME)
# ==============================================================================
PIECE_VALUES_MG = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

PIECE_VALUES_EG = {
    chess.PAWN: 125,
    chess.KNIGHT: 310,
    chess.BISHOP: 335,
    chess.ROOK: 530,
    chess.QUEEN: 950,
    chess.KING: 20000,
}

# Trọng số tính game phase: Knight=1, Bishop=1, Rook=2, Queen=4 (Tổng 2 bên = 24)
PHASE_WEIGHTS = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
    chess.KING: 0,
}
TOTAL_PHASE = 24


# ==============================================================================
# 2. PIECE-SQUARE TABLES (MG & EG) - TỪ GÓC NHÌN QUÂN TRẮNG (RANK 1 -> RANK 8)
# Square 0 = A1, Square 7 = H1, Square 56 = A8, Square 63 = H8
# ==============================================================================

# PAWN PST
PAWN_PST_MG = [
      0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0, -10, -10,   0,   0,   0,
      5,   5,  10,  20,  20,  10,   5,   5,
      5,  10,  15,  25,  25,  15,  10,   5,
     10,  15,  20,  30,  30,  20,  15,  10,
     20,  25,  30,  35,  35,  30,  25,  20,
     50,  50,  50,  50,  50,  50,  50,  50,
      0,   0,   0,   0,   0,   0,   0,   0,
]

PAWN_PST_EG = [
      0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,
     10,  10,  10,  10,  10,  10,  10,  10,
     20,  20,  20,  25,  25,  20,  20,  20,
     40,  40,  45,  50,  50,  45,  40,  40,
     70,  75,  80,  85,  85,  80,  75,  70,
    120, 120, 120, 120, 120, 120, 120, 120,
      0,   0,   0,   0,   0,   0,   0,   0,
]

# KNIGHT PST
KNIGHT_PST_MG = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,  10,  20,  25,  25,  20,  10, -30,
    -30,  10,  20,  25,  25,  20,  10, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]

KNIGHT_PST_EG = [
    -40, -30, -20, -20, -20, -20, -30, -40,
    -30, -15,  -5,   0,   0,  -5, -15, -30,
    -20,  -5,  10,  15,  15,  10,  -5, -20,
    -20,   0,  15,  20,  20,  15,   0, -20,
    -20,   0,  15,  20,  20,  15,   0, -20,
    -20,  -5,  10,  15,  15,  10,  -5, -20,
    -30, -15,  -5,   0,   0,  -5, -15, -30,
    -40, -30, -20, -20, -20, -20, -30, -40,
]

# BISHOP PST
BISHOP_PST_MG = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -10,  10,  10,  15,  15,  10,  10, -10,
    -10,   5,  15,  20,  20,  15,   5, -10,
    -10,   5,  15,  20,  20,  15,   5, -10,
    -10,  10,  10,  15,  15,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]

BISHOP_PST_EG = [
    -15, -10,  -5,  -5,  -5,  -5, -10, -15,
    -10,   0,   0,   0,   0,   0,   0, -10,
     -5,   0,  10,  10,  10,  10,   0,  -5,
     -5,   5,  10,  15,  15,  10,   5,  -5,
     -5,   5,  10,  15,  15,  10,   5,  -5,
     -5,   0,  10,  10,  10,  10,   0,  -5,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -15, -10,  -5,  -5,  -5,  -5, -10, -15,
]

# ROOK PST
ROOK_PST_MG = [
      0,   0,   5,  10,  10,   5,   0,   0,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     20,  25,  25,  25,  25,  25,  25,  20,
      0,   0,   5,  10,  10,   5,   0,   0,
]

ROOK_PST_EG = [
      0,   0,   5,   5,   5,   5,   0,   0,
      0,   0,   5,   5,   5,   5,   0,   0,
      0,   5,  10,  10,  10,  10,   5,   0,
      5,  10,  10,  15,  15,  10,  10,   5,
      5,  10,  10,  15,  15,  10,  10,   5,
      5,  10,  10,  15,  15,  10,  10,   5,
     25,  30,  30,  30,  30,  30,  30,  25,
      5,   5,  10,  10,  10,  10,   5,   5,
]

# QUEEN PST
QUEEN_PST_MG = [
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -10,   5,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,  10,  10,   5,   0,  -5,
     -5,   0,   5,  10,  10,   5,   0,  -5,
    -10,   0,   5,   5,   5,   5,   0, -10,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
]

QUEEN_PST_EG = [
    -15, -10,  -5,   0,   0,  -5, -10, -15,
    -10,   0,   5,  10,  10,   5,   0, -10,
     -5,   5,  15,  20,  20,  15,   5,  -5,
      0,  10,  20,  25,  25,  20,  10,   0,
      0,  10,  20,  25,  25,  20,  10,   0,
     -5,   5,  15,  20,  20,  15,   5,  -5,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -15, -10,  -5,   0,   0,  -5, -10, -15,
]

# KING PST (Middlegame: an toàn ở góc nhập thành; Endgame: chủ động tiến ra trung tâm)
KING_PST_MG = [
     25,  35,  15,   0,   0,  10,  35,  25,
     15,  20,   0, -10, -10,   0,  20,  15,
    -10, -20, -20, -30, -30, -20, -20, -10,
    -25, -35, -40, -50, -50, -40, -35, -25,
    -35, -45, -50, -60, -60, -50, -45, -35,
    -45, -55, -60, -70, -70, -60, -55, -45,
    -55, -65, -70, -80, -80, -70, -65, -55,
    -65, -75, -80, -90, -90, -80, -75, -65,
]

KING_PST_EG = [
    -50, -30, -20, -15, -15, -20, -30, -50,
    -30, -10,   5,  15,  15,   5, -10, -30,
    -20,   5,  25,  35,  35,  25,   5, -20,
    -15,  15,  35,  45,  45,  35,  15, -15,
    -15,  15,  35,  45,  45,  35,  15, -15,
    -20,   5,  25,  35,  35,  25,   5, -20,
    -30, -10,   5,  15,  15,   5, -10, -30,
    -50, -30, -20, -15, -15, -20, -30, -50,
]

PST_MAP_MG = {
    chess.PAWN: PAWN_PST_MG,
    chess.KNIGHT: KNIGHT_PST_MG,
    chess.BISHOP: BISHOP_PST_MG,
    chess.ROOK: ROOK_PST_MG,
    chess.QUEEN: QUEEN_PST_MG,
    chess.KING: KING_PST_MG,
}

PST_MAP_EG = {
    chess.PAWN: PAWN_PST_EG,
    chess.KNIGHT: KNIGHT_PST_EG,
    chess.BISHOP: BISHOP_PST_EG,
    chess.ROOK: ROOK_PST_EG,
    chess.QUEEN: QUEEN_PST_EG,
    chess.KING: KING_PST_EG,
}


# ==============================================================================
# 3. BITMASKS TIỀN TÍNH TOÁN CHO ĐÁNH GIÁ NHANH (PRECOMPUTED BITMASKS)
# ==============================================================================
FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]
ADJACENT_FILES_MASKS = [
    ((chess.BB_FILES[f - 1] if f > 0 else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0))
    for f in range(8)
]

PASSED_PAWN_MASKS_WHITE = [0] * 64
PASSED_PAWN_MASKS_BLACK = [0] * 64
CONNECTED_PAWN_MASKS_WHITE = [0] * 64
CONNECTED_PAWN_MASKS_BLACK = [0] * 64
KNIGHT_OUTPOST_SUPPORT_WHITE = [0] * 64
KNIGHT_OUTPOST_SUPPORT_BLACK = [0] * 64
KNIGHT_OUTPOST_ENEMY_WHITE = [0] * 64
KNIGHT_OUTPOST_ENEMY_BLACK = [0] * 64

for sq in range(64):
    f = chess.square_file(sq)
    r = chess.square_rank(sq)

    # Passed pawn mask: các ô ở các cột f-1, f, f+1 trước mặt tốt
    pw_mask = 0
    pb_mask = 0
    for af in range(max(0, f - 1), min(8, f + 2)):
        for ar in range(r + 1, 8):
            pw_mask |= (1 << chess.square(af, ar))
        for ar in range(0, r):
            pb_mask |= (1 << chess.square(af, ar))
    PASSED_PAWN_MASKS_WHITE[sq] = pw_mask
    PASSED_PAWN_MASKS_BLACK[sq] = pb_mask

    # Connected pawn mask: tốt bạn ở (f-1, r-1), (f+1, r-1), (f-1, r), (f+1, r)
    cw_mask = 0
    cb_mask = 0
    for df in (-1, 1):
        if 0 <= f + df <= 7:
            # Ngang hàng (Phalanx)
            cw_mask |= (1 << chess.square(f + df, r))
            cb_mask |= (1 << chess.square(f + df, r))
            # Hàng chéo sau bảo vệ
            if r > 0:
                cw_mask |= (1 << chess.square(f + df, r - 1))
            if r < 7:
                cb_mask |= (1 << chess.square(f + df, r + 1))
    CONNECTED_PAWN_MASKS_WHITE[sq] = cw_mask
    CONNECTED_PAWN_MASKS_BLACK[sq] = cb_mask

    # Knight outpost masks
    sw_mask = 0
    sb_mask = 0
    ew_mask = 0
    eb_mask = 0
    for df in (-1, 1):
        if 0 <= f + df <= 7:
            if r > 0:
                sw_mask |= (1 << chess.square(f + df, r - 1))
            if r < 7:
                sb_mask |= (1 << chess.square(f + df, r + 1))
            # Tốt đối phương ở cột kề có thể đẩy xua đuổi
            for ar in range(r, 8):
                ew_mask |= (1 << chess.square(f + df, ar))
            for ar in range(0, r + 1):
                eb_mask |= (1 << chess.square(f + df, ar))
    KNIGHT_OUTPOST_SUPPORT_WHITE[sq] = sw_mask
    KNIGHT_OUTPOST_SUPPORT_BLACK[sq] = sb_mask
    KNIGHT_OUTPOST_ENEMY_WHITE[sq] = ew_mask
    KNIGHT_OUTPOST_ENEMY_BLACK[sq] = eb_mask


# ==============================================================================
# 4. TÍNH GAME PHASE (TAPERED EVALUATION)
# ==============================================================================
def calculate_game_phase(board: chess.Board) -> int:
    """
    Tính giai đoạn ván cờ (0 -> 24):
    24: Opening / early middlegame (đầy đủ quân lớn).
     0: Endgame (hết quân lớn, chỉ còn Tốt/Vua).
    """
    phase = 0
    for piece_type, weight in PHASE_WEIGHTS.items():
        if weight > 0:
            count = (board.pieces_mask(piece_type, chess.WHITE) | board.pieces_mask(piece_type, chess.BLACK)).bit_count()
            phase += count * weight
    return max(0, min(TOTAL_PHASE, phase))


# ==============================================================================
# 5. ĐÁNH GIÁ VẬT CHẤT & PST (MATERIAL & PST MG/EG)
# ==============================================================================
def evaluate_material_and_pst(board: chess.Board) -> tuple[int, int]:
    """
    Lượng giá vật chất và Piece-Square Table cho cả hai giai đoạn:
    Trả về (mg_net, eg_net) từ góc nhìn Trắng (White - Black).
    """
    white_mg = 0
    white_eg = 0
    black_mg = 0
    black_eg = 0

    for square, piece in board.piece_map().items():
        ptype = piece.piece_type
        pst_mg = PST_MAP_MG[ptype]
        pst_eg = PST_MAP_EG[ptype]

        if piece.color == chess.WHITE:
            white_mg += PIECE_VALUES_MG[ptype] + pst_mg[square]
            white_eg += PIECE_VALUES_EG[ptype] + pst_eg[square]
        else:
            mirrored_sq = square ^ 56
            black_mg += PIECE_VALUES_MG[ptype] + pst_mg[mirrored_sq]
            black_eg += PIECE_VALUES_EG[ptype] + pst_eg[mirrored_sq]

    return (white_mg - black_mg, white_eg - black_eg)


# ==============================================================================
# 6. ĐÁNH GIÁ CẤU TRÚC TỐT (PAWN STRUCTURE EVALUATION)
# ==============================================================================
PASSED_BONUS_MG = (0, 0, 10, 20, 35, 70, 120, 0)
PASSED_BONUS_EG = (0, 0, 15, 30, 60, 110, 180, 0)


def _eval_side_pawns_fast(pawns_mask: int, enemy_pawns_mask: int, is_white: bool) -> tuple[int, int]:
    mg = 0
    eg = 0

    passed_masks = PASSED_PAWN_MASKS_WHITE if is_white else PASSED_PAWN_MASKS_BLACK
    connected_masks = CONNECTED_PAWN_MASKS_WHITE if is_white else CONNECTED_PAWN_MASKS_BLACK

    # 1. Doubled & Isolated Pawns (theo từng cột 0..7)
    for f in range(8):
        file_pawns = pawns_mask & FILE_MASKS[f]
        count = file_pawns.bit_count()
        if count > 1:
            extra = count - 1
            mg -= extra * 20
            eg -= extra * 25

        if count > 0:
            if (pawns_mask & ADJACENT_FILES_MASKS[f]) == 0:
                mg -= count * 15
                eg -= count * 20

    # 2. Passed & Connected Pawns (lặp qua các bit set của pawns_mask)
    temp_mask = pawns_mask
    while temp_mask:
        lsb = temp_mask & -temp_mask
        sq = lsb.bit_length() - 1
        temp_mask ^= lsb

        r = chess.square_rank(sq)
        effective_rank = r if is_white else (7 - r)

        # Passed pawn: không có tốt đối phương cản đường hoặc ở cột kề phía trước
        if (enemy_pawns_mask & passed_masks[sq]) == 0:
            mg += PASSED_BONUS_MG[effective_rank]
            eg += PASSED_BONUS_EG[effective_rank]

        # Connected pawn: có tốt đồng minh phòng thủ hoặc ngang hàng kề cạnh
        if (pawns_mask & connected_masks[sq]) != 0:
            mg += 10
            eg += 12

    return mg, eg


def evaluate_pawn_structure(board: chess.Board) -> tuple[int, int]:
    """
    Lượng giá toàn diện cấu trúc tốt 2 phe bằng bitboard.
    Trả về (mg_net, eg_net) từ góc nhìn Trắng (White - Black).
    """
    white_pawns = board.pieces_mask(chess.PAWN, chess.WHITE)
    black_pawns = board.pieces_mask(chess.PAWN, chess.BLACK)

    w_mg, w_eg = _eval_side_pawns_fast(white_pawns, black_pawns, is_white=True)
    b_mg, b_eg = _eval_side_pawns_fast(black_pawns, white_pawns, is_white=False)

    return (w_mg - b_mg, w_eg - b_eg)


# ==============================================================================
# 7. ĐÁNH GIÁ AN TOÀN CỦA VUA (KING SAFETY EVALUATION)
# ==============================================================================
def _eval_king_safety_side_fast(board: chess.Board, color: chess.Color) -> int:
    king_sq = board.king(color)
    if king_sq is None:
        return 0

    enemy_color = not color
    has_enemy_queen = bool(board.pieces_mask(chess.QUEEN, enemy_color))
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)

    safety = 0
    is_white = (color == chess.WHITE)
    my_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, enemy_color)

    if (is_white and kr <= 2) or (not is_white and kr >= 5):
        if kf >= 5:
            shield_files = (5, 6, 7)
        elif kf <= 2:
            shield_files = (0, 1, 2)
        else:
            shield_files = (max(0, kf - 1), kf, min(7, kf + 1))
            safety -= 35  # Phạt vua kẹt ở trung tâm

        home_rank = 1 if is_white else 6
        for f in shield_files:
            file_pawns = my_pawns & FILE_MASKS[f]
            if file_pawns == 0:
                safety -= 25
            else:
                if is_white:
                    lowest_sq = (file_pawns & -file_pawns).bit_length() - 1
                    diff = chess.square_rank(lowest_sq) - home_rank
                else:
                    highest_sq = file_pawns.bit_length() - 1
                    diff = home_rank - chess.square_rank(highest_sq)

                if diff == 0:
                    safety += 0
                elif diff == 1:
                    safety -= 10
                else:
                    safety -= 20
    else:
        safety -= 60

    # Cột mở & nửa mở sát vua
    for f in (kf - 1, kf, kf + 1):
        if 0 <= f <= 7:
            f_mask = FILE_MASKS[f]
            has_my_p = bool(my_pawns & f_mask)
            has_opp_p = bool(enemy_pawns & f_mask)

            if not has_my_p and not has_opp_p:
                safety -= 25
            elif not has_my_p:
                safety -= 15

    if not has_enemy_queen:
        safety = int(safety * 0.3)

    return safety


def evaluate_king_safety(board: chess.Board) -> tuple[int, int]:
    """
    Lượng giá an toàn Vua 2 bên bằng bitboard.
    Chủ yếu tác động ở Middlegame; ở Endgame vua cần tự do hoạt động.
    Trả về (mg_net, eg_net) từ góc nhìn Trắng (White - Black).
    """
    w_safety = _eval_king_safety_side_fast(board, chess.WHITE)
    b_safety = _eval_king_safety_side_fast(board, chess.BLACK)
    return (w_safety - b_safety, 0)


# ==============================================================================
# 8. ĐÁNH GIÁ ĐỘ CƠ ĐỘNG & PHỐI HỢP QUÂN (MOBILITY & COORDINATION)
# ==============================================================================
def _eval_mobility_side_fast(board: chess.Board, color: chess.Color) -> tuple[int, int]:
    mg = 0
    eg = 0

    friendly_occ = board.occupied_co[color]
    enemy_color = not color
    my_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, enemy_color)
    is_white = (color == chess.WHITE)

    # 1. Cặp Tượng (Bishop Pair)
    bishops_mask = board.pieces_mask(chess.BISHOP, color)
    if bishops_mask.bit_count() >= 2:
        mg += 35
        eg += 50

    # 2. Độ cơ động (Mobility)
    # Knight Mobility (~4 cp)
    knights_mask = board.pieces_mask(chess.KNIGHT, color)
    temp = knights_mask
    while temp:
        sq = (temp & -temp).bit_length() - 1
        temp &= temp - 1
        count = (board.attacks(sq).mask & ~friendly_occ).bit_count()
        mg += count * 4
        eg += count * 4

    # Bishop Mobility (~5 cp)
    temp = bishops_mask
    while temp:
        sq = (temp & -temp).bit_length() - 1
        temp &= temp - 1
        count = (board.attacks(sq).mask & ~friendly_occ).bit_count()
        mg += count * 5
        eg += count * 5

    # Rook Mobility (~3 cp) & Open files & 7th rank
    rooks_mask = board.pieces_mask(chess.ROOK, color)
    target_7th_rank = 6 if is_white else 1
    temp = rooks_mask
    while temp:
        sq = (temp & -temp).bit_length() - 1
        temp &= temp - 1
        count = (board.attacks(sq).mask & ~friendly_occ).bit_count()
        mg += count * 3
        eg += count * 3

        rf = chess.square_file(sq)
        rr = chess.square_rank(sq)
        f_mask = FILE_MASKS[rf]
        has_my_p = bool(my_pawns & f_mask)
        has_en_p = bool(enemy_pawns & f_mask)

        if not has_my_p and not has_en_p:
            mg += 25
            eg += 25
        elif not has_my_p and has_en_p:
            mg += 15
            eg += 15

        if rr == target_7th_rank:
            mg += 30
            eg += 40

    # Queen Mobility (~2 cp)
    queens_mask = board.pieces_mask(chess.QUEEN, color)
    temp = queens_mask
    while temp:
        sq = (temp & -temp).bit_length() - 1
        temp &= temp - 1
        count = (board.attacks(sq).mask & ~friendly_occ).bit_count()
        mg += count * 2
        eg += count * 2

    # 3. Tiền đồn của Mã (Knight Outposts)
    outpost_support = KNIGHT_OUTPOST_SUPPORT_WHITE if is_white else KNIGHT_OUTPOST_SUPPORT_BLACK
    outpost_enemy = KNIGHT_OUTPOST_ENEMY_WHITE if is_white else KNIGHT_OUTPOST_ENEMY_BLACK
    valid_ranks = (3, 4, 5) if is_white else (4, 3, 2)

    temp = knights_mask
    while temp:
        sq = (temp & -temp).bit_length() - 1
        temp &= temp - 1
        if chess.square_rank(sq) in valid_ranks:
            if (my_pawns & outpost_support[sq]) != 0:
                if (enemy_pawns & outpost_enemy[sq]) == 0:
                    mg += 25
                    eg += 15

    return mg, eg


def evaluate_mobility_and_coordination(board: chess.Board) -> tuple[int, int]:
    """
    Lượng giá độ cơ động và phối hợp quân cho 2 bên bằng bitboard.
    Trả về (mg_net, eg_net) từ góc nhìn Trắng (White - Black).
    """
    w_mg, w_eg = _eval_mobility_side_fast(board, chess.WHITE)
    b_mg, b_eg = _eval_mobility_side_fast(board, chess.BLACK)
    return (w_mg - b_mg, w_eg - b_eg)


# ==============================================================================
# 9. HÀM TỔNG HỢP: TAPERED EVALUATION (COMPLEX EVALUATE)
# ==============================================================================
def evaluate_board(board: chess.Board) -> int:
    """
    Hàm lượng giá hoàn chỉnh theo Hướng 2 (Domain Knowledge & Positional Evaluation):
    Total Evaluation = Material + PST_tapered + PawnStructure + KingSafety + Mobility
    Kết quả trả về theo góc nhìn của bên đang tới lượt (board.turn).
    """
    # 1. Trạng thái kết thúc ván
    if board.is_checkmate():
        return -100_000

    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0

    # 2. Tính hệ số giai đoạn ván cờ (Game phase: 0 = endgame, 24 = opening)
    phase = calculate_game_phase(board)

    # 3. Tổng hợp điểm Middlegame và Endgame
    mat_mg, mat_eg = evaluate_material_and_pst(board)
    pawn_mg, pawn_eg = evaluate_pawn_structure(board)
    king_mg, king_eg = evaluate_king_safety(board)
    mob_mg, mob_eg = evaluate_mobility_and_coordination(board)

    mg_total = mat_mg + pawn_mg + king_mg + mob_mg
    eg_total = mat_eg + pawn_eg + king_eg + mob_eg

    # 4. Nội suy tuyến tính theo phase (Tapered evaluation)
    white_score = (mg_total * phase + eg_total * (TOTAL_PHASE - phase)) // TOTAL_PHASE

    # 5. Trả về điểm theo góc nhìn bên đang tới lượt (Negamax)
    return white_score if board.turn == chess.WHITE else -white_score


def evaluate_breakdown(board: chess.Board) -> dict:
    """
    Trả về chi tiết điểm số từng thành phần (phục vụ debug, hiển thị UI và báo cáo).
    """
    phase = calculate_game_phase(board)
    mat_mg, mat_eg = evaluate_material_and_pst(board)
    pawn_mg, pawn_eg = evaluate_pawn_structure(board)
    king_mg, king_eg = evaluate_king_safety(board)
    mob_mg, mob_eg = evaluate_mobility_and_coordination(board)

    mg_total = mat_mg + pawn_mg + king_mg + mob_mg
    eg_total = mat_eg + pawn_eg + king_eg + mob_eg
    white_score = (mg_total * phase + eg_total * (TOTAL_PHASE - phase)) // TOTAL_PHASE

    return {
        "phase": phase,
        "material_pst_mg": mat_mg,
        "material_pst_eg": mat_eg,
        "pawn_structure_mg": pawn_mg,
        "pawn_structure_eg": pawn_eg,
        "king_safety_mg": king_mg,
        "king_safety_eg": king_eg,
        "mobility_mg": mob_mg,
        "mobility_eg": mob_eg,
        "total_mg": mg_total,
        "total_eg": eg_total,
        "white_tapered_score": white_score,
        "turn_score": white_score if board.turn == chess.WHITE else -white_score,
    }


class PositionalEvaluator:
    """Wrapper class cho các hàm lượng giá thế trận Hướng 2."""
    evaluate = staticmethod(evaluate_board)
    breakdown = staticmethod(evaluate_breakdown)
    phase = staticmethod(calculate_game_phase)
