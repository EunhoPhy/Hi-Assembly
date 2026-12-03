"""Pre-registered historical hypotheses (written BEFORE looking at any model output).

Each changed word carries the transition (era pair) at which a new sense or a new
dominant referent is expected, and the dated event behind it.  Stable words are
basic-vocabulary characters whose meaning should not move.

Era codes (src/corpus.py): E1 1392-1468, E2 1469-1567, E3 1567-1623,
E4 1623-1674, E5 1674-1776, E6 1776-1863.
"""

CHANGED = {
    # char: (expected transition, event year, hypothesis)
    "淸": ("E3>E4", 1636, "맑다·청렴 → 청(淸) 왕조. 1636 국호 淸, 병자호란"),
    "汗": ("E3>E4", 1627, "땀 → 칸(汗, 후금/청의 군주). 정묘·병자호란"),
    "虜": ("E3>E4", 1627, "오랑캐 일반(왜·여진) → 후금/청 군대"),
    "胡": ("E3>E4", 1627, "북방 이민족 일반 → 만주(후금/청)"),
    "黨": ("E2>E3", 1575, "무리·향당 → 붕당(東人/西人). 1575 을해분당"),
    "東": ("E2>E3", 1575, "방위 → 방위 + 당파명(東人)"),
    "西": ("E2>E3", 1575, "방위 → 방위 + 당파명(西人)"),
    "倭": ("E2>E3", 1592, "왜구(해적) → 침략군(임진왜란)"),
    "錢": ("E4>E5", 1678, "동전·속전 → 유통 화폐(상평통보 1678)"),
    "邪": ("E5>E6", 1791, "사특함 → 사학(邪學, 천주교). 1791 진산사건, 1801 신유박해"),
    "洋": ("E5>E6", 1801, "큰 바다 → 서양(西洋·洋舶)"),
    "服": ("E3>E4", 1659, "옷·복종 → 상복(服制) 논쟁. 1659/1674 예송"),
}

STABLE = list("山水雨雪風雲馬牛父母兄弟米布石木火江河春秋一二三五十百千日年田家門")


# Sense axes: anchor characters for each competing sense, fixed in advance.
# A word's sense profile in a period = cosine of its period vector with the
# (time-averaged) centroid of each anchor group.
SENSE_AXES = {
    "淸": {"국가(청)": "虜胡倭使兵", "청렴": "白廉潔介節", "청직(淸要)": "要顯選望職", "지명": "州縣郡道"},
    "倭": {"해적(倭寇)": "寇掠船捕", "전쟁": "兵陣戰亂", "교린·교역": "商館譯交"},
    "黨": {"역모 무리": "逆叛謀誅", "붕당": "偏朋論私"},
    "錢": {"공납·징수": "貢納徵稅", "시장·유통": "價賣買貿"},
    "邪": {"간사·아첨": "慝侫諂奸", "이단·요술": "妖術惑敎"},
}
