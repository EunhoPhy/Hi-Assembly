// Team slide deck for docs/PHYSICS_PRIMER.md (two-camp Ising model, field reversal, inverse problem).
// Needs pptxgenjs (npm) and the pptx skill's apply_theme.js; figures from make_figures.py.
//   NODE_PATH=<dir with node_modules> node docs/physics_primer/build_deck.js <apply_theme.js path>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const DIR = __dirname;
const OUT = path.join(DIR, "물리_입문_발표.pptx");
const FONT = "Malgun Gothic";
const THEME = {
  name: "Two-camp Ising",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "191919", lt1: "FFFFFF", dk2: "1F2A44", lt2: "EEF1F6",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "6A4CE2",
    accent5: "F2A600", accent6: "666666", hlink: "257DE0", folHlink: "6A4CE2",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "두 진영 이징 모델 입문";
const C = pres.SchemeColor;
const W = 13.333;

// ---------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.2, fontSize: 18, color: C.background2, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.8, w: 11.7, h: 1.2, fontSize: 36, bold: true, color: C.background1, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.4, fontSize: 18, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent6, fontFace: FONT },
});

// ---------- helpers
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
// place an image inside a box, keeping aspect ratio; align left/center
function img(slide, name, x, y, maxW, maxH, align = "center") {
  const f = path.join(DIR, name);
  const s = pngSize(f);
  let w = maxW, h = (maxW * s.h) / s.w;
  if (h > maxH) { h = maxH; w = (maxH * s.w) / s.h; }
  const dx = align === "center" ? (maxW - w) / 2 : 0;
  slide.addImage({ path: f, x: x + dx, y, w, h, altText: name, objectName: name });
  return { x: x + dx, y, w, h };
}
function text(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, valign: "top", margin: 0.05 }, o));
}
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function badge(slide, x, y, label, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.62, h: 0.62, fill: { color: fill }, line: { color: fill }, objectName: "badge " + label });
  slide.addText(label, { isTextBox: true, x, y, w: 0.62, h: 0.62, align: "center", valign: "middle", fontSize: 18, bold: true, color: C.background1, margin: 0 });
}
function bullets(items, size = 16) {
  return items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8, fontSize: size } }));
}
let section = "";
function slide(master, title) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function newSection(t) { section = t; pres.addSection({ title: t }); }

// ================================================================ slides
newSection("시작");
let s = slide("TITLE_DARK", "두 진영 이징 모델로 보는\n개념어의 의미 분화");
s.addText("비전공자를 위한 물리 입문 · 선형대수와 미적분만으로 따라가기 · 2026-12-07", { placeholder: "body" });
s.addNotes("이 발표는 docs/PHYSICS_PRIMER.md를 슬라이드로 옮긴 것입니다. 수식 유도는 문서에 더 자세히 있습니다.");

s = slide("CONTENT", "한 장 요약: 네 개의 재료");
const four = [
  ["1", "스핀 s = ±1", "용례 하나가 두 뜻 중 어느 쪽을 썼는가", C.accent1],
  ["2", "장 h", "바깥에서 한쪽 뜻으로 미는 힘\n(정당 정체성, 여야 지위)", C.accent2],
  ["3", "결합 J, K", "우리 진영은 따라 하고(+J)\n상대 진영과는 반대로 간다(−K)", C.accent3],
  ["4", "역문제", "데이터에서 J, K, 장을 거꾸로 찾기\n= 로지스틱 회귀", C.accent4],
];
four.forEach(([n, h, d, col], i) => {
  const x = 0.6 + i * 3.08;
  card(s, x, 1.6, 2.85, 3.0, C.background2, "card " + n);
  badge(s, x + 0.25, 1.85, n, col);
  text(s, h, { x: x + 0.25, y: 2.65, w: 2.4, h: 0.6, fontSize: 20, bold: true, color: C.text2 });
  text(s, d, { x: x + 0.25, y: 3.3, w: 2.45, h: 1.8, fontSize: 15 });
});
text(s, "핵심: 결합의 합 λ = J + K가 1을 넘으면, 장이 없어도 진영 차이가 스스로 생기고 장이 뒤집혀도 쉽게 바뀌지 않는다", { x: 0.6, y: 5.0, w: 12.1, h: 0.9, fontSize: 18, bold: true, color: C.text2 });
s.addNotes("네 개의 재료만 기억하면 됩니다. 나머지 슬라이드는 이 넷을 조합해 문턱, 대칭 깨짐, 히스테리시스를 유도합니다.");

s = slide("CONTENT", "질문: 지금 모델은 반강자성 이징이고, 역이징으로 푸는가");
card(s, 0.6, 1.5, 5.9, 3.9, C.background2, "model card");
text(s, "모델: 맞다", { x: 0.9, y: 1.7, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: C.accent1 });
s.addText(bullets([
  "정확한 이름은 두 부격자 평균장 이징",
  "진영 안은 강자성(+J), 진영 사이는 반강자성(−K)",
  "한 진영의 부호를 뒤집으면 그냥 강자성체(Mattis 모델)",
  "질서변수는 진영 차이 m_s, 두 장은 모두 스태거드 장",
]), { isTextBox: true, x: 0.9, y: 2.35, w: 5.4, h: 3.8, color: C.text1, valign: "top" });
card(s, 6.83, 1.5, 5.9, 3.9, C.background2, "solve card");
text(s, "푸는 법: 두 단계", { x: 7.13, y: 1.7, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: C.accent2 });
s.addText(bullets([
  "주 분석: 장만 있는 모델(J = K = 0)의 역문제 = 진영 × 집권 로지스틱 회귀",
  "확장: 지난 분기 진영 평균 두 열을 더하면 운동학적(로지스틱 동역학) 역이징 → J, K 추정",
  "평형 역이징(에너지 모델)은 쓰지 않음: 정규화 상수 계산 불가, 상세균형 가정 근거 약함",
]), { isTextBox: true, x: 7.13, y: 2.35, w: 5.4, h: 3.8, color: C.text1, valign: "top" });
s.addNotes("원 설계의 위원회 네트워크 J_ij 대신 진영 단위로 합니다. 식별이 약하다는 점은 마지막 부분의 한계에서 다룹니다.");

// ---------------------------------------------------------------- basics
newSection("기본 재료");
s = slide("SECTION_DARK", "1부. 스핀, 장, 결합");
s.addText("용례 하나에서 진영 전체의 운동방정식까지", { placeholder: "body" });

s = slide("CONTENT", "스핀: 용례 하나는 두 뜻 중 하나다");
card(s, 0.6, 1.6, 5.9, 2.2, C.background2, "plus card");
text(s, "s = +1", { x: 0.9, y: 1.8, w: 5.3, h: 0.7, fontSize: 30, bold: true, color: C.accent1 });
text(s, "'공정' = 절차의 공정\n(규칙대로 했는가)", { x: 0.9, y: 2.6, w: 5.3, h: 1.0, fontSize: 17 });
card(s, 6.83, 1.6, 5.9, 2.2, C.background2, "minus card");
text(s, "s = −1", { x: 7.13, y: 1.8, w: 5.3, h: 0.7, fontSize: 30, bold: true, color: C.accent2 });
text(s, "'공정' = 결과의 공정\n(결과가 고르게 나뉘었는가)", { x: 7.13, y: 2.6, w: 5.3, h: 1.0, fontSize: 17 });
s.addText(bullets([
  "판정법: 용례를 임베딩하고, 두 뜻의 앵커 단어로 만든 의미축에 투영한 점수의 부호",
  "어느 뜻을 +1로 부를지는 임의의 약속 → 부호를 바꿔도 변하지 않는 양만 보고한다",
]), { isTextBox: true, x: 0.6, y: 4.3, w: 12.1, h: 2.0, color: C.text1, valign: "top" });
s.addNotes("예시의 두 뜻은 설명용입니다. 실제 앵커 단어는 사전 등록 문서에서 정합니다.");

s = slide("CONTENT", "장: 로그 오즈가 힘에 비례하면 tanh가 나온다");
text(s, "가정 하나", { x: 0.6, y: 1.45, w: 5.6, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
text(s, "log [ P(+1) / P(−1) ] = 2h", { x: 0.6, y: 1.95, w: 5.6, h: 0.55, fontSize: 22, bold: true, color: C.accent1 });
text(s, "로지스틱 회귀와 똑같은 가정이다. 이것을 P(+1) + P(−1) = 1과 연립하면", { x: 0.6, y: 2.6, w: 5.6, h: 0.8, fontSize: 16 });
img(s, "eq_prob.png", 0.6, 3.45, 5.6, 0.9, "left");
s.addText(bullets([
  "h = 0이면 반반, h가 크면 거의 항상 한쪽",
  "tanh는 이 모델 전체에서 '힘 → 평균 응답' 변환기",
]), { isTextBox: true, x: 0.6, y: 4.7, w: 5.6, h: 1.6, color: C.text1, valign: "top" });
img(s, "fig_logistic.png", 6.5, 1.45, 6.2, 5.0);
s.addNotes("인수 2는 식을 대칭으로 만드는 약속입니다. 물리에서는 볼츠만 분포에 에너지 E = −sh를 넣은 것과 같습니다.");

s = slide("CONTENT", "자화: 진영 평균 두 개를 차이와 합으로 바꾼다");
text(s, "m_A, m_B = 진영 A, B의 평균 s (−1에서 +1 사이)", { x: 0.6, y: 1.45, w: 12.1, h: 0.5, fontSize: 18, color: C.text1 });
const stat = [
  ["m_s = (m_A − m_B) / 2", "스태거드 자화 = 진영 간 차이", "우리 연구의 주인공", C.accent1],
  ["m_u = (m_A + m_B) / 2", "균일 자화 = 함께 움직인 정도", "통시적 의미 변화", C.accent3],
];
stat.forEach(([f, a, b, col], i) => {
  const x = 0.6 + i * 6.23;
  card(s, x, 2.15, 5.9, 2.0, C.background2, "stat " + i);
  text(s, f, { x: x + 0.3, y: 2.3, w: 5.3, h: 0.7, fontSize: 24, bold: true, color: col });
  text(s, a + "\n" + b, { x: x + 0.3, y: 3.05, w: 5.3, h: 0.95, fontSize: 16 });
});
s.addTable([
  [{ text: "상황", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
   { text: "m_A", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
   { text: "m_B", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
   { text: "m_s", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
   { text: "m_u", options: { bold: true, color: C.background1, fill: { color: C.text2 } } }],
  ["A는 X, B는 Y를 씀 (완전 분화)", "+1", "−1", "+1", "0"],
  ["둘 다 X로 옮겨 감 (함께 변화)", "+1", "+1", "0", "+1"],
  ["반반씩 섞어 씀", "0", "0", "0", "0"],
], { x: 0.6, y: 4.45, w: 12.1, colW: [5.3, 1.7, 1.7, 1.7, 1.7], fontSize: 15, fontFace: FONT, color: C.text1, border: { type: "solid", pt: 0.75, color: "D0D5DD" }, rowH: 0.42, align: "left", valign: "middle" });
s.addNotes("두 양을 나눠야 '모두가 뜻을 바꾼 것'과 '진영이 갈라진 것'이 섞이지 않습니다.");

s = slide("CONTENT", "결합과 운동방정식: 지난번 남들이 쓴 뜻이 나를 민다");
img(s, "eq_update.png", 0.6, 1.5, 12.1, 0.85);
const rows = [
  ["+J", "우리 진영이 지난번 X를 많이 썼으면 나도 X 쪽으로 (따라 하기)", C.accent1],
  ["−K", "상대 진영이 X를 많이 썼으면 나는 Y 쪽으로 (반대로 가기)", C.accent2],
  ["h_A", "바깥에서 걸린 장 (정체성, 여야 지위)", C.accent3],
];
rows.forEach(([k, d, col], i) => {
  const y = 2.75 + i * 0.95;
  card(s, 0.6, y, 1.3, 0.75, col, "coef " + k);
  text(s, k, { x: 0.6, y, w: 1.3, h: 0.75, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  text(s, d, { x: 2.15, y: y + 0.08, w: 10.5, h: 0.6, fontSize: 17, valign: "middle" });
});
text(s, "평균장 근사: 각 의원이 '자기 진영 평균'과 '상대 진영 평균'만 본다고 단순화 → 한 시기씩 갱신하는 운동학적(kinetic) 이징", { x: 0.6, y: 5.75, w: 12.1, h: 0.8, fontSize: 16, color: C.text2, bold: true });
s.addNotes("의원 수가 많으면 큰 수의 법칙으로 실제 평균이 tanh 안의 기댓값 근처에 모입니다. B 진영 식은 A와 B를 바꾼 것입니다.");

// ---------------------------------------------------------------- threshold
newSection("문턱과 대칭 깨짐");
s = slide("SECTION_DARK", "2부. 문턱 λ = 1과 대칭 깨짐");
s.addText("게이지 변환, 고유값, 자기일관 방정식", { placeholder: "body" });

s = slide("CONTENT", "반강자성은 부호 약속만 바꾸면 강자성이다");
card(s, 0.6, 1.55, 5.6, 3.3, C.background2, "before");
text(s, "원래 모델", { x: 0.9, y: 1.7, w: 5.0, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
s.addShape(pres.shapes.OVAL, { x: 1.2, y: 2.6, w: 1.4, h: 1.4, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "camp A" });
s.addText("A", { isTextBox: true, x: 1.2, y: 2.6, w: 1.4, h: 1.4, align: "center", valign: "middle", fontSize: 26, bold: true, color: C.background1, margin: 0 });
s.addShape(pres.shapes.OVAL, { x: 4.2, y: 2.6, w: 1.4, h: 1.4, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: "camp B" });
s.addText("B", { isTextBox: true, x: 4.2, y: 2.6, w: 1.4, h: 1.4, align: "center", valign: "middle", fontSize: 26, bold: true, color: C.background1, margin: 0 });
s.addShape(pres.shapes.LINE, { x: 2.65, y: 3.3, w: 1.5, h: 0, line: { color: C.text1, width: 2 }, objectName: "link" });
text(s, "−K", { x: 2.65, y: 2.8, w: 1.5, h: 0.45, fontSize: 18, bold: true, align: "center" });
text(s, "각 진영 안 +J", { x: 0.9, y: 4.15, w: 5.0, h: 0.5, fontSize: 15, align: "center" });
s.addShape(pres.shapes.RIGHT_ARROW, { x: 6.35, y: 2.85, w: 0.65, h: 0.6, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: "arrow" });
card(s, 7.13, 1.55, 5.6, 3.3, C.background2, "after");
text(s, "B의 부호를 뒤집은 뒤 (m′_B = −m_B)", { x: 7.43, y: 1.7, w: 5.0, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
s.addShape(pres.shapes.OVAL, { x: 7.73, y: 2.6, w: 1.4, h: 1.4, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "camp A2" });
s.addText("A", { isTextBox: true, x: 7.73, y: 2.6, w: 1.4, h: 1.4, align: "center", valign: "middle", fontSize: 26, bold: true, color: C.background1, margin: 0 });
s.addShape(pres.shapes.OVAL, { x: 10.73, y: 2.6, w: 1.4, h: 1.4, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "camp B2" });
s.addText("B′", { isTextBox: true, x: 10.73, y: 2.6, w: 1.4, h: 1.4, align: "center", valign: "middle", fontSize: 26, bold: true, color: C.background1, margin: 0 });
s.addShape(pres.shapes.LINE, { x: 9.18, y: 3.3, w: 1.5, h: 0, line: { color: C.text1, width: 2 }, objectName: "link2" });
text(s, "+K", { x: 9.18, y: 2.8, w: 1.5, h: 0.45, fontSize: 18, bold: true, align: "center" });
text(s, "모든 결합이 양수 = 강자성체", { x: 7.43, y: 4.15, w: 5.0, h: 0.5, fontSize: 15, align: "center" });
s.addText(bullets([
  "tanh가 홀함수(tanh(−x) = −tanh x)라서 B 식에 −1을 곱하면 −K가 +K로 바뀐다",
  "강자성체에서 알려진 결과(문턱, 대칭 깨짐, 히스테리시스)를 그대로 쓸 수 있다",
  "두 진영 구조에는 좌절(모순되는 결합)이 없다 → 스핀글라스 같은 현상은 기대하지 않는다",
]), { isTextBox: true, x: 0.6, y: 5.1, w: 12.1, h: 1.7, color: C.text1, valign: "top" });
s.addNotes("이 변환에서 강자성체의 자화가 원래 문제의 진영 차이 m_s가 됩니다.");

s = slide("CONTENT", "선형화와 고유값: 진영 차이는 J + K배씩 자란다");
text(s, "작은 m에서 tanh x ≈ x (테일러 전개)  →  행렬 곱", { x: 0.6, y: 1.45, w: 6.3, h: 0.5, fontSize: 17, bold: true, color: C.text2 });
s.addTable([
  [{ text: "J", options: { align: "center" } }, { text: "−K", options: { align: "center" } }],
  [{ text: "−K", options: { align: "center" } }, { text: "J", options: { align: "center" } }],
], { x: 0.9, y: 2.1, w: 2.2, colW: [1.1, 1.1], rowH: 0.6, fontSize: 22, fontFace: FONT, bold: true, color: C.text2, fill: { color: C.background2 }, border: { type: "solid", pt: 1, color: "FFFFFF" }, valign: "middle" });
text(s, "M =", { x: 0.0, y: 2.4, w: 0.85, h: 0.6, fontSize: 20, bold: true, align: "right" });
text(s, "M (1, 1) = (J − K)(1, 1)\nM (1, −1) = (J + K)(1, −1)", { x: 3.4, y: 2.15, w: 3.6, h: 1.2, fontSize: 18 });
img(s, "eq_modes.png", 0.6, 3.75, 6.3, 0.75, "left");
const calls = [["λ_u = J − K", "함께 움직임 m_u", C.accent3], ["λ_s = J + K", "진영 차이 m_s", C.accent1]];
calls.forEach(([v, l, col], i) => {
  const x = 7.3 + i * 2.75;
  card(s, x, 1.55, 2.55, 2.0, C.background2, "call " + i);
  text(s, v, { x: x + 0.15, y: 1.75, w: 2.25, h: 0.8, fontSize: 24, bold: true, color: col, align: "center" });
  text(s, l, { x: x + 0.15, y: 2.6, w: 2.25, h: 0.6, fontSize: 15, align: "center" });
});
card(s, 7.3, 3.85, 5.3, 2.6, C.text2, "threshold card");
text(s, "m_s(t) ≈ λ_s^t · m_s(0)", { x: 7.55, y: 4.0, w: 4.8, h: 0.6, fontSize: 20, bold: true, color: C.background1 });
text(s, "λ_s < 1: 작은 차이가 사라진다\nλ_s > 1: 작은 차이가 자란다\n→ 문턱은 J + K = 1", { x: 7.55, y: 4.65, w: 4.8, h: 1.6, fontSize: 17, color: C.background1 });
s.addNotes("고유벡터 (1,1)은 두 진영이 같이 움직이는 방향, (1,−1)은 반대로 움직이는 방향입니다. 이후 λ는 λ_s를 뜻합니다.");

s = slide("CONTENT", "정상 상태 m = tanh(λm): 문턱 위에서는 해가 셋이다");
const a = img(s, "fig_selfconsistent.png", 0.6, 1.45, 6.0, 4.3);
img(s, "fig_bifurcation.png", 6.8, 1.45, 5.9, 4.3);
text(s, "곡선의 원점 기울기 = λ. λ > 1이면 곡선이 직선 위로 올라갔다 휘어 내려와 교점이 0, ±m* 셋", { x: 0.6, y: 5.95, w: 6.0, h: 0.9, fontSize: 14, color: C.accent6 });
text(s, "테일러 전개 tanh x ≈ x − x³/3을 넣으면 m* ≈ ±√(3(λ − 1))", { x: 6.8, y: 5.95, w: 5.9, h: 0.9, fontSize: 14, color: C.accent6 });
s.addNotes("두 진영이 대칭(m_A = m, m_B = −m)이고 장이 없으면 운동방정식의 정상 상태는 m = tanh(λm)입니다.");

s = slide("SECTION_DARK", "방정식은 방향을 정하지 않는다");
s.addText("λ > 1이면 m = 0은 불안정하다. +m*와 −m* 중 어느 쪽으로 갈지는 처음의 작은 요동이 정한다. 이것이 자발적 대칭 깨짐(SSB)이다.", { placeholder: "body" });
s.addNotes("'어느 진영이 어느 뜻을 쥐는지는 우연'이라는 직관의 수학적 내용입니다. 안정성은 f'(m) = λ(1 − m²)의 크기가 1보다 작은지로 판정합니다.");

s = slide("CONTENT", "감수율: 장의 메아리를 모두 더하면 1/(1 − λ)");
text(s, "m(t+1) = λm(t) + h를 0에서 시작해 반복", { x: 0.6, y: 1.45, w: 5.8, h: 0.5, fontSize: 17, bold: true, color: C.text2 });
s.addTable([
  ["m(1)", "h"],
  ["m(2)", "h + λh"],
  ["m(3)", "h + λh + λ²h"],
  ["m(∞)", "h (1 + λ + λ² + …) = h / (1 − λ)"],
], { x: 0.6, y: 2.05, w: 5.8, colW: [1.2, 4.6], rowH: 0.48, fontSize: 16, fontFace: FONT, color: C.text1, fill: { color: C.background2 }, border: { type: "solid", pt: 1, color: "FFFFFF" }, valign: "middle" });
img(s, "eq_chi.png", 0.6, 4.2, 5.8, 0.85, "left");
text(s, "장이 한 번 밀고, 결과가 결합을 통해 메아리치며 더해진다(등비급수). λ → 1이면 작은 장에도 큰 진영 차이", { x: 0.6, y: 5.25, w: 5.8, h: 1.2, fontSize: 15 });
img(s, "fig_susceptibility.png", 6.7, 1.45, 6.0, 4.4);
text(s, "실제 국회는 단어당 화자가 수십 명 → 무한대 대신 둥근 봉우리. 발산과 임계지수는 재지 않는다", { x: 6.7, y: 6.0, w: 6.0, h: 0.8, fontSize: 14, color: C.accent6 });
s.addNotes("원 설계의 증폭비 G는 이 χ와 같은 생각입니다. 사람 수만큼의 요동(약 1/√n)이 늘 섞이므로 발산은 관측되지 않습니다.");

// ---------------------------------------------------------------- experiment
newSection("우리 실험");
s = slide("SECTION_DARK", "3부. 장이 뒤집힐 때");
s.addText("히스테리시스와 정권 교체 실험", { placeholder: "body" });

s = slide("CONTENT", "히스테리시스: 문턱 위에서는 장을 되돌려도 안 돌아온다");
img(s, "fig_hysteresis.png", 0.6, 1.4, 12.1, 4.3);
card(s, 0.6, 5.85, 12.1, 1.0, C.background2, "hc card");
text(s, "보자력 h_c: m = tanh(λm + h)를 h(m) = artanh(m) − λm으로 풀고 dh/dm = 0  →  m_t = √(1 − 1/λ),  h_c = λ m_t − artanh(m_t)   (λ = 1.6이면 0.27)", { x: 0.85, y: 5.95, w: 11.6, h: 0.8, fontSize: 15, valign: "middle" });
s.addNotes("λ ≤ 1이면 m_t가 실수가 아니므로 꼭짓점이 없고, 히스테리시스도 없습니다.");

s = slide("CONTENT", "두 장과 정권 교체: 교체가 두 원인을 갈라 놓는다");
img(s, "eq_fields.png", 0.6, 1.5, 5.5, 0.8, "left");
s.addText(bullets([
  "η_p: 보수 +1, 진보 −1 (정체성의 장 β)",
  "g(t): 보수 집권 +1, 진보 집권 −1 (지위의 장 α)",
  "둘 다 η_p에 붙음 → 둘 다 스태거드 장",
]), { isTextBox: true, x: 0.6, y: 2.5, w: 5.6, h: 1.9, color: C.text1, valign: "top" });
img(s, "eq_r.png", 0.6, 4.55, 5.6, 1.1, "left");
text(s, "χ도, 뜻에 붙인 부호 약속도 약분된다", { x: 0.6, y: 5.85, w: 5.6, h: 0.5, fontSize: 15, color: C.accent6 });
const tl = [["교체 전", "β + α", "두 원인이 늘 함께 → 구별 불가", C.accent6], ["교체 후", "β − α", "정체성은 그대로, 지위만 뒤집힘", C.accent2]];
tl.forEach(([t, v, d, col], i) => {
  const y = 1.5 + i * 2.55;
  card(s, 6.83, y, 5.9, 2.25, C.background2, "tl " + i);
  text(s, t, { x: 7.1, y: y + 0.15, w: 2.5, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
  text(s, v, { x: 7.1, y: y + 0.7, w: 5.4, h: 0.8, fontSize: 32, bold: true, color: col });
  text(s, d, { x: 7.1, y: y + 1.5, w: 5.4, h: 0.6, fontSize: 15 });
});
s.addNotes("두 교체(2017, 2022)는 방향이 반대인 두 번의 장 반전입니다. 2017년으로 단어를 분류하고 2022년으로 한 번만 시험합니다.");

s = slide("CONTENT", "네 가지 시나리오: 뒤집혔는가, 어떻게 뒤집혔는가");
img(s, "fig_scenarios.png", 0.6, 1.35, 12.1, 3.6);
s.addTable([
  [{ text: "시나리오", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
   { text: "교체 직후 r", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
   { text: "시간 모양", options: { bold: true, color: C.background1, fill: { color: C.text2 } } }],
  ["① 지위 우세 (α ≫ β)", "약 −1", "곧바로 뒤집힘"],
  ["② 정체성 우세 (β ≫ α)", "약 +1", "유지"],
  ["③ 섞임 (λ < 1)", "(β − α) / (β + α)", "즉시 새 값으로 옮겨 가 머묾"],
  ["④ 히스테리시스 (λ > 1)", "약 +1", "버티다가 한꺼번에 뒤집힘"],
], { x: 0.6, y: 5.05, w: 12.1, colW: [4.3, 3.3, 4.5], rowH: 0.34, fontSize: 13, fontFace: FONT, color: C.text1, border: { type: "solid", pt: 0.75, color: "D0D5DD" }, valign: "middle" });
s.addNotes("②와 ④는 교체 직후 모습이 같습니다. 둘을 가르는 것은 교체 뒤의 시간 모양입니다. 그림은 평균장 모델의 가상 시뮬레이션입니다.");

// ---------------------------------------------------------------- inverse
newSection("역문제");
s = slide("SECTION_DARK", "4부. 역문제: 데이터에서 매개변수 찾기");
s.addText("운동학적 역이징 = 로지스틱 회귀", { placeholder: "body" });

s = slide("CONTENT", "역이징은 지연된 진영 평균을 넣은 로지스틱 회귀다");
text(s, "용례 k가 받는 힘 H_k가 주어지면 P(s_k) = e^(s_k H_k) / 2cosh H_k. 로그를 모두 더하면", { x: 0.6, y: 1.45, w: 6.4, h: 0.8, fontSize: 16 });
img(s, "eq_loglik.png", 0.6, 2.3, 6.4, 0.75, "left");
text(s, "y_k = (1 + s_k)/2로 바꾸면", { x: 0.6, y: 3.25, w: 6.4, h: 0.45, fontSize: 16 });
img(s, "eq_logit.png", 0.6, 3.75, 6.4, 0.85, "left");
text(s, "경사 = Σ (관측 s_k − 예측 tanh H_k) × 특징  →  로지스틱 회귀와 같은 꼴. statsmodels로 바로 푼다", { x: 0.6, y: 4.85, w: 6.4, h: 1.2, fontSize: 15, color: C.text2, bold: true });
s.addTable([
  [{ text: "H_k에 넣는 열", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
   { text: "추정하는 것", options: { bold: true, color: C.background1, fill: { color: C.text2 } } }],
  ["η_p (진영)", "정체성의 장 β"],
  ["η_p × g(t) (진영 × 집권)", "지위의 장 α"],
  ["지난 분기 우리 진영 평균", "J (확장)"],
  ["지난 분기 상대 진영 평균", "−K (확장)"],
  ["단어 × 시기 효과", "뉴스 같은 공통 충격"],
  ["화자 무작위효과", "사람마다 다른 버릇"],
], { x: 7.3, y: 1.5, w: 5.4, colW: [3.0, 2.4], rowH: 0.5, fontSize: 14, fontFace: FONT, color: C.text1, border: { type: "solid", pt: 0.75, color: "D0D5DD" }, valign: "middle" });
text(s, "회귀 계수 = 매개변수 × 2", { x: 7.3, y: 5.3, w: 5.4, h: 0.5, fontSize: 15, color: C.accent6 });
s.addNotes("주 분석은 위 두 줄(β, α)만 넣은 모델입니다. 아래 두 줄을 더하면 결합 J, K가 추정되는 확장 분석이 됩니다.");

s = slide("CONTENT", "할 수 있는 것과 하지 않는 것");
card(s, 0.6, 1.5, 5.9, 3.2, C.background2, "can");
text(s, "할 수 있음", { x: 0.9, y: 1.7, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: C.accent3 });
s.addText(bullets([
  "정체성의 장 β 대 지위의 장 α",
  "비율 r의 부호와 크기",
  "교체 뒤 시간 모양으로 히스테리시스 판정",
  "(탐색적) 진영 단위 J, K, 이완 시간",
]), { isTextBox: true, x: 0.9, y: 2.35, w: 5.4, h: 3.0, color: C.text1, valign: "top" });
card(s, 6.83, 1.5, 5.9, 3.2, C.background2, "cannot");
text(s, "하지 않음", { x: 7.13, y: 1.7, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: C.accent2 });
s.addText(bullets([
  "임계지수: 사람 수가 적고, 임계점까지 거리를 조절할 수 없음",
  "감수율 발산: 유한계에서는 봉우리만 생김",
  "평형 에너지·비열: 숨은 공통 입력이 가짜 임계 신호를 만듦",
  "위원회 네트워크 J_ij: 자료가 희소함",
]), { isTextBox: true, x: 7.13, y: 2.35, w: 5.4, h: 3.0, color: C.text1, valign: "top" });
text(s, "주의: 뉴스가 몇 주씩 같은 방향으로 밀면 J처럼 보인다 · 뜻 판정 오류 ε는 J, K를 (1 − 2ε)배로 줄인다 · 교체 뒤 관측은 약 2년뿐", { x: 0.6, y: 5.0, w: 12.1, h: 0.9, fontSize: 15, color: C.text2 });
s.addNotes("주의 세 가지는 대조어 비교, 사람 라벨로 ε 측정, '구별 불가' 보고로 각각 대응합니다.");

newSection("정리");
s = slide("TITLE_DARK", "정리");
s.addText([
  { text: "1. 용례 = 스핀, 정당 정체성과 여야 지위 = 두 스태거드 장, 따라 하기와 반대로 가기 = 결합", options: { breakLine: true } },
  { text: "2. J + K > 1이면 진영 차이가 스스로 생기고, 장이 뒤집혀도 버틴다 (히스테리시스)", options: { breakLine: true } },
  { text: "3. 정권 교체 = 지위의 장만 뒤집는 실험. 뒤집혔는가와 어떻게 뒤집혔는가를 본다", options: { breakLine: true } },
  { text: "4. 역문제는 로지스틱 회귀로 푼다. 자세한 유도는 docs/PHYSICS_PRIMER.md" },
], { placeholder: "body" });
s.addNotes("다음 단계: 사전 등록 문서 확정, 의미축 구현, 2017년 교체로 단어 분류.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
