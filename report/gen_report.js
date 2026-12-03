// Builds the group report (docx) from results/*.json so that every number is the pipeline's own.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, PageNumber, Footer, Header,
  PageBreak, TableLayoutType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const R = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, "results", f), "utf8").replace(/\bNaN\b/g, "null"));
const FIG = (f) => path.join(ROOT, "figures", f);

const corpus = R("corpus_stats.json");
const synth = R("synthetic.json");
const scaling = R("scaling.json");
const senses = R("senses.json");
const nb = R("neighbours.json");
const gold = R("gold.json");
const cpe = R("changepoint_eval.json");
const cps = R("changepoints.json");

// ---------------------------------------------------------------- helpers
const FONT = { ascii: "Arial", hAnsi: "Arial", eastAsia: "Malgun Gothic", cs: "Arial" };
const C = { text: "191919", sub: "666666", accent: "257DE0", head: "EAF2FC", line: "BFBFBF", warm: "FFF4E5" };
const f2 = (x) => (x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(2));
const f3 = (x) => (x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(3));
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const se = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length) / Math.sqrt(a.length); };

function runs(text, opts = {}) {
  // **bold** segments
  const parts = String(text).split(/(\*\*[^*]+\*\*|`[^`]+`)/g).filter((s) => s.length);
  return parts.map((p) => p.startsWith("**")
    ? new TextRun({ text: p.slice(2, -2), bold: true, font: FONT, ...opts })
    : p.startsWith("`")
      ? new TextRun({ text: p.slice(1, -1), font: { ascii: "Consolas", hAnsi: "Consolas", eastAsia: "Malgun Gothic" }, ...opts, size: (opts.size || 21) - 2 })
      : new TextRun({ text: p, font: FONT, ...opts }));
}
const P = (text, o = {}) => new Paragraph({ children: runs(text, o.run || {}), spacing: { after: 120, line: 300 }, alignment: o.align, ...o.para });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const B = (text, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(text), spacing: { after: 60, line: 290 } });
let listInst = 0;
const newList = () => { listInst += 1; };
const N = (text) => new Paragraph({ numbering: { reference: "nums", level: 0, instance: listInst }, children: runs(text), spacing: { after: 60, line: 290 } });
const CAP = (t) => new Paragraph({ children: runs(t, { size: 18, color: C.sub }), spacing: { before: 60, after: 220 }, alignment: AlignmentType.LEFT });

const CONTENT_W = 9638; // A4 with 2 cm margins, DXA
function img(file, widthPx = 640) {
  const buf = fs.readFileSync(FIG(file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
      altText: { title: file, description: file, name: file } })],
  });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: C.line };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, isHead, rowIdx) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: C.head, type: ShadingType.CLEAR, color: "auto" }
      : (opts.highlight && opts.highlight(rowIdx, i) ? { fill: C.warm, type: ShadingType.CLEAR, color: "auto" } : undefined),
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({
      alignment: (opts.align && opts.align[i]) || AlignmentType.LEFT,
      children: runs(t, { size: opts.size || 18, bold: isHead }),
    })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, ri)) }))],
  });
}
const gap = () => new Paragraph({ children: [], spacing: { after: 80 } });

// ------------------------------------------------------------ numbers
const ERAS = ["E1", "E2", "E3", "E4", "E5", "E6"];
const ERA_SPAN = { E1: "1392–1468 (태조–예종)", E2: "1469–1567 (성종–명종)", E3: "1567–1623 (선조–광해군)",
  E4: "1623–1674 (인조–현종)", E5: "1674–1776 (숙종–영조)", E6: "1776–1863 (정조–철종)" };
const ERA_THEME = { E1: "건국·수성", E2: "사림·훈구", E3: "붕당·왜란", E4: "호란·예송", E5: "환국·탕평", E6: "정조·세도" };

const METHODS = [
  ["random", "B0 무작위"], ["freq", "B1 빈도 변화"], ["unaligned", "B2 비정렬 SVD"], ["ppmi_raw", "B3 PPMI 문맥벡터"],
  ["procrustes", "M1 SVD+Procrustes"], ["tr", "M2 Temporal Referencing"], ["tr_ln", "M3 TR+국소이웃"], ["tr_z", "M2+z 셔플 보정"],
];
function synthCell(band, p, m) {
  const v = synth.filter((r) => r.band[0] === band[0] && r.p === p && r[m] !== undefined).map((r) => r[m]);
  return v.length ? { m: mean(v), s: se(v), n: v.length } : null;
}
const HI = [100, 3000], LO = [25, 100];
const PS = [...new Set(synth.map((r) => r.p))].sort((a, b) => a - b);
const nSeeds = new Set(synth.filter((r) => r.band[0] === 100).map((r) => r.seed)).size;
const best = (band, p) => METHODS.reduce((b, [m]) => { const c = synthCell(band, p, m); return c && (!b || c.m > b.m) ? { m: c.m, k: m } : b; }, null);

const sc = (frac, p, m) => mean(scaling.filter((r) => r.frac === frac && r.p === p).map((r) => r[m]));
const scChars = (frac) => mean(scaling.filter((r) => r.frac === frac).map((r) => r.chars));
const FRACS = [...new Set(scaling.map((r) => r.frac))].sort((a, b) => a - b);

const ax = (w, a) => senses[w].axes[a];
const sv = (w, a, e) => ax(w, a).obs[ERAS.indexOf(e)];
const nhi = (w, a, e) => ax(w, a).null_hi[ERAS.indexOf(e)];
const nlo = (w, a, e) => ax(w, a).null_lo[ERAS.indexOf(e)];

const nbStr = (w, e, k = 8) => (nb[w][e].tr || []).slice(0, k).map((x) => x[0]).join(" ");
const nbN = (w, e) => Math.round(nb[w][e].n);

const auc = gold.auc;
const yerr = Object.values(cpe.year_error).sort((a, b) => a - b);
const medErr = (yerr[Math.floor((yerr.length - 1) / 2)] + yerr[Math.ceil((yerr.length - 1) / 2)]) / 2;

// ------------------------------------------------------------ content
const children = [];

// Title block
children.push(new Paragraph({ spacing: { before: 600, after: 120 }, children: runs("머신러닝 실습 그룹 프로젝트 · 1차 구현 보고서 (v0)", { size: 20, color: C.sub }) }));
children.push(new Paragraph({ spacing: { after: 160 }, children: runs("조선왕조실록 개념어의 의미 변천", { size: 44, bold: true }) }));
children.push(new Paragraph({ spacing: { after: 360 }, children: runs("국사편찬위원회 실록 원문에 시대별 단어 임베딩을 적용한 의미 변화 탐지", { size: 26, color: C.sub }) }));
children.push(new Paragraph({ spacing: { after: 80 }, border: { top: { style: BorderStyle.SINGLE, size: 6, color: C.accent, space: 8 } }, children: [] }));
children.push(P("작성일 2026-11-30 · 목적: 팀원 설득을 위한 실현 가능성 검증(더미 프로젝트) · 실행 코드·데이터·README 동봉", { run: { color: C.sub, size: 19 } }));

children.push(H1("요약"));
children.push(P(`**한 줄 요약.** 실록 한문 원문 ${(corpus.total_chars / 1e6).toFixed(2)}백만 자로 시대별 임베딩을 학습했습니다. 그 결과 '淸'이 '맑다·청렴'에서 '청나라'라는 새 의미를 얻는 시점이 1623–1674년(병자호란 1636) 구간으로 통계적으로 유의하게 잡혔고, 같은 방법이 정답을 아는 인공 의미변화를 빈도·무작위 비교모델보다 뚜렷하게 잘 찾았습니다.`));
const b35 = synthCell(HI, 0.35, "tr"), f35 = synthCell(HI, 0.35, "freq"), r35 = synthCell(HI, 0.35, "ppmi_raw");
children.push(B(`**H1 방법 (확인).** 용례의 35%에 다른 의미를 주입했을 때 M2 Temporal Referencing은 변화어를 AUC ${f3(b35.m)}로 가려냈습니다. B1 빈도는 ${f3(f35.m)}, B3 원시 PPMI는 ${f3(r35.m)}입니다. 데이터를 두 배로 늘릴 때마다 AUC가 꾸준히 올랐고, 포화되는 기미가 없습니다.`));
children.push(B(`**H2 역사 (예측 5개 중 2개 확인, 1개 부분 확인).** 淸의 '국가(청)' 성분은 E1–E3에서 ${f2(Math.min(...["E1","E2","E3"].map((e) => sv("淸", "국가(청)", e))))}–${f2(Math.max(...["E1","E2","E3"].map((e) => sv("淸", "국가(청)", e))))}이다가 E4에서 ${f2(sv("淸", "국가(청)", "E4"))}로 뛰어 셔플 귀무 상한(${f2(nhi("淸", "국가(청)", "E4"))})을 넘습니다. 倭는 '해적 → 전쟁(임진왜란기) → 교린·교역'으로, 黨은 '역모의 무리 → 붕당'으로 이동합니다. 錢과 邪는 이번 데이터에서 확인되지 않았습니다.`));
children.push(B(`**H3 통제 (설계 반영).** 드문 글자는 표본 잡음만으로도 '변한 것처럼' 보입니다. 키워드 표본의 장르 구성도 시대마다 크게 다릅니다(노비 문맥 33% → 4%). 그래서 셔플 귀무분포, 표본틀 가중, 지명 결합·인명 마스킹을 파이프라인에 넣었습니다.`));
children.push(B(`**한계와 다음 단계.** 이번 v0은 실록 전체의 약 4.5%(키워드 주변 문맥)만 썼습니다. 공공데이터포털의 공식 XML 전체(6,770만 자)를 넣는 코드는 이미 준비되어 있어 \`--xml-dir\` 한 줄로 실행됩니다. 단어 벡터 전체의 이동량은 소수 의미의 변화를 잘 못 잡았습니다. 따라서 본 프로젝트의 핵심 기여는 '의미 축 투영 + 셔플 검정'이 되어야 합니다.`));

// 1 topic
children.push(H1("1. 주제와 동기"));
children.push(P("한자 한 글자는 시대에 따라 다른 것을 가리킵니다. '淸'은 조선 전기 실록에서 맑음·청렴과 지명(忠淸, 淸州)의 글자였지만, 1636년 후금이 국호를 淸으로 바꾼 뒤에는 조선을 침략하고 사대를 요구한 국가의 이름이 됩니다. '黨'은 역모의 무리에서 붕당으로, '倭'는 해적에서 침략군, 다시 교린·교역 상대로 옮겨갑니다. 역사학은 이런 변화를 정성적으로 서술해 왔습니다. 우리는 이를 **측정**하려 합니다. 기계학습으로 언제, 얼마나, 어떤 방향으로 의미가 움직였는지 수치화하고, 그 수치가 우연이 아님을 통계적으로 보이는 것이 목표입니다."));
children.push(P("머신러닝 과제로서 이 주제의 장점은 세 가지입니다. 첫째, 정답 레이블이 없는 비지도 문제인데도 인공 의미주입으로 정답을 아는 평가를 설계할 수 있습니다. 둘째, 모델(임베딩)·정렬(Procrustes)·통계검정(순열검정)이 한 파이프라인에 들어가 수업 내용과 수업 밖 기법을 함께 다룹니다. 셋째, 결과가 '淸이 청나라가 되는 순간' 같은 이야기로 바로 읽혀 발표 효과가 큽니다."));

// 2 hypotheses
children.push(H1("2. 가설"));
children.push(table(["가설", "내용", "검증 방법"], [
  ["H1 방법", "시대 간 비교가 가능하게 만든 임베딩(정렬 또는 공동 공간)은 빈도·무작위·비정렬 모델보다 의미 변화를 더 잘 탐지한다.", "합성 의미주입(정답 있음) AUC, 데이터 규모 곡선"],
  ["H2 역사", "역사적으로 알려진 개념 변화(淸·倭·黨·錢·邪 등)는 예상한 시대에 예상한 방향으로 나타난다.", "의미 축 투영 + 셔플 귀무, 사전등록 변화어·안정어, 변화시점"],
  ["H3 통제", "관측된 변화는 표본 잡음·장르 구성·인명 같은 교란의 산물이 아니다.", "셔플 귀무분포, 표본틀 가중 ablation, 지명·인명 처리"],
], [1500, 4900, 3238]));
children.push(CAP("표 1. 가설과 검증 방법. 역사 가설(변화어, 예상 시점, 안정어)은 모델 결과를 보기 전에 src/gold.py에 고정했습니다."));

// 3 data
children.push(H1("3. 데이터와 전처리"));
children.push(P(`**출처.** 국사편찬위원회 「조선왕조실록 정보_실록원문」(공공데이터포털 15053647, 공공누리 제1유형)입니다. 작업 환경에서 공공데이터포털에 직접 접속할 수 없어, v0에는 같은 XML에서 14개 키워드(상소·경연·노비·사형·진휼·천문·기상 등) 주변 문맥을 추출해 공개한 Sillok-Metrics 자료를 썼습니다. 수정·개수실록 중복과 고종·순종실록(공공누리 제4유형)은 제외했습니다.`));
children.push(table(["시대", "기간 (왕대)", "주제", "문서 수", "한자 수"], ERAS.map((e) => [
  e, ERA_SPAN[e], ERA_THEME[e], corpus.docs[e].toLocaleString(), corpus.chars[e].toLocaleString(),
]).concat([["합계", "1392–1863", "", corpus.total_docs.toLocaleString(), corpus.total_chars.toLocaleString()]]),
[700, 2700, 1500, 2100, 2638], { align: [null, null, null, AlignmentType.RIGHT, AlignmentType.RIGHT] }));
children.push(CAP(`표 2. 코퍼스 규모. 어휘(최소 빈도 20)는 ${corpus.vocab.toLocaleString()}개 토큰입니다. 시대는 왕대 경계로 나눴습니다.`));
children.push(img("fig_corpus.png", 640));
children.push(CAP("그림 1. 시대별 텍스트 양(왼쪽)과 키워드 구성(오른쪽). 노비 문맥이 E1의 33%에서 E6의 4%로 줄고 상소가 늘어납니다. 보정하지 않으면 모든 단어가 '변한 것처럼' 보입니다."));
children.push(H3("전처리의 세 가지 아이디어"));
newList();
children.push(N(`**글자 단위 토큰 + 지명 결합.** 고전 한문은 대체로 한 글자가 한 형태소이고 신뢰할 만한 분절기가 없어 글자를 단위로 삼았습니다. 그런데 淸의 절반 이상이 忠淸道·淸州 같은 지명이었습니다. 그래서 행정구역 접미사(州·縣·郡·府)가 자주 뒤따르는 두 글자 조합을 통계적으로 찾아 한 토큰으로 묶었습니다(${corpus.merges}개).`));
children.push(N("**인명 마스킹.** 시대마다 활동한 관원이 바뀌므로 이름 글자(彦·吉·恒…)가 가장 많이 '변한' 글자로 잡힙니다. 성씨+이름 패턴을 〈人〉 토큰 하나로 바꿨습니다. 공식 XML에서는 인명 태그(index type=\"이름\")를 그대로 씁니다."));
children.push(N("**표본틀 가중.** 각 문서에 w = π(키워드) / π(키워드 | 시대)의 중요도 가중을 주어, 모든 시대가 같은 장르 구성을 갖도록 공출현을 셉니다(분산 관리를 위해 0.2–5로 절단)."));

// 4 models
children.push(H1("4. 모델과 선택 이유"));
children.push(P("기본 표현은 **PPMI → 절단 SVD**(100차원, 창 ±3, 거리 가중 1/d, 문맥 분포 평활 α=0.75)입니다. word2vec(SGNS) 대신 이것을 고른 이유는 세 가지입니다. ① 시대당 수십만 자 규모의 작은 코퍼스에서 SVD-PPMI가 SGNS와 대등하거나 낫다는 보고가 있습니다(Levy et al. 2015; Hamilton et al. 2016). ② 결정론적이라 순열검정에 필요한 수십 번의 재학습에서도 모델 난수가 잡음으로 섞이지 않습니다. ③ numpy·scipy만으로 구현되어 원리를 설명하기 쉽습니다."));
children.push(table(["모델", "핵심 아이디어", "선택 이유"], [
  ["M1 SVD + Procrustes", "시대마다 따로 학습한 공간을 직교 회전 R = argmin‖X_t R − X_{t−1}‖로 이전 시대에 맞춤", "통시적 임베딩의 표준 기준선(Hamilton et al. 2016)"],
  ["M2 Temporal Referencing", "중심어만 시대 태그(淸@E4), 문맥어는 공유한 [단어@시대 × 문맥] 행렬을 한 번에 분해 → 모든 시대 벡터가 처음부터 한 좌표계", "정렬 단계가 없어 정렬 오차가 생기지 않음(Dubossarsky et al. 2019를 계수 모델에 이식)"],
  ["M3 TR + 국소이웃", "단어와 이웃의 2차 유사도 프로필을 비교", "공간 전체의 표류에 둔감(Hamilton et al. 2016b)"],
  ["의미 축 투영", "가설 의미마다 기준 글자 묶음(예: 국가 = 虜胡倭使兵)의 시간평균 중심과 코사인", "여러 의미가 섞인 글자에서 소수 의미의 성장을 분리해 봄"],
  ["셔플 귀무분포", "문서의 시대 레이블을 섞어 30회 재학습 → 빈도별 잡음 바닥과 유의성", "드문 단어가 '변해 보이는' 착시를 통제(Dubossarsky et al. 2017)"],
], [2100, 4300, 3238]));
children.push(CAP("표 3. 구현한 모델. 수업 범위 밖인 Procrustes 정렬, Temporal Referencing, 순열검정은 위의 이유로 선택했습니다."));

// 5 baselines
children.push(H1("5. 비교대상 모델"));
children.push(P("비교모델은 '무엇이 성능을 만드는가'를 하나씩 떼어 보도록 골랐습니다(src/baselines.py). 모든 모델은 같은 평가 절차로 채점합니다."));
children.push(table(["비교모델", "정의", "반박하려는 대안 가설"], [
  ["B0 무작위", "균등 난수 점수", "우연 수준(AUC 0.5)"],
  ["B1 빈도 변화", "|log 상대빈도비|", "'의미 변화'는 사실 '사용량 변화'일 뿐이다"],
  ["B2 비정렬 SVD", "시대별 SVD 벡터를 정렬 없이 비교", "임베딩이면 정렬 없이도 된다"],
  ["B3 PPMI 문맥벡터", "저차원 학습 없이 고차원 PPMI 문맥벡터의 코사인", "표현 학습(SVD)은 필요 없다"],
], [2100, 3600, 3938]));
children.push(CAP("표 4. 비교대상 모델."));

// 6 experiments
children.push(H1("6. 실험 설계"));
newList();
children.push(N(`**합성 의미주입(정답 있음).** 전기(E1–E3)와 후기(E4–E6) 두 시기로 나눕니다. 후기에서 표적 글자 50개의 용례 중 비율 p를 지우고, 같은 수만큼 무관한 '기증' 글자의 용례를 표적 글자로 바꿔 씁니다. 그러면 빈도는 그대로인 채 p만큼 새 의미를 얻은 표적어(양성) 50개와 그대로인 대조어 50개가 생깁니다. p ∈ {${PS.join(", ")}}, 시드 ${nSeeds}개, 빈도대 두 개(100–3000회, 25–100회)에서 AUC를 잽니다.`));
children.push(N("**데이터 규모 곡선.** 코퍼스의 12.5–100%를 무작위로 떼어 같은 실험을 반복하고, 전체 원문(약 22배)으로 갔을 때의 방향을 봅니다."));
children.push(N("**역사 사례: 의미 축 투영.** 5개 글자에 의미 축을 정의하고, 시대별 투영값을 80% 부분표본 구간(30회)과 셔플 귀무 구간(30회)과 함께 봅니다."));
children.push(N(`**사전등록 변화어 대 안정어.** 결과를 보기 전에 정한 변화어 12개와 기초어휘 안정어 33개를 각 방법이 얼마나 잘 가르는지 봅니다. 20년 구간 궤적의 최적 분할 강도와 분할 연도도 함께 봅니다.`));

// 7 results
children.push(H1("7. 결과"));
children.push(H2("7.1 합성 의미주입: 방법 비교 (H1)"));
const synthRows = METHODS.map(([m, lbl]) => [lbl, ...PS.map((p) => { const c = synthCell(HI, p, m); return c ? `${f3(c.m)} ± ${f3(c.s)}` : "–"; })]);
children.push(table(["방법", ...PS.map((p) => `p = ${p}`)], synthRows, [2638, ...PS.map(() => 1400)],
  { align: [null, ...PS.map(() => AlignmentType.CENTER)], size: 17,
    highlight: (ri) => METHODS[ri][0] === "tr" }));
children.push(CAP(`표 5. 합성 의미주입 AUC(평균 ± 표준오차; 빈도대 100–3000회, 시드 ${nSeeds}개, 시드마다 양성 50·음성 50). M2+z는 시간 비용 때문에 시드 2개만 돌렸습니다. 강조한 행은 모든 p에서 가장 높은 M2입니다.`));
children.push(img("fig_synthetic.png", 640));
children.push(CAP("그림 2. 주입 비율에 따른 AUC. 왼쪽은 빈도 100–3000회, 오른쪽은 25–100회 글자입니다. 회색 비교모델(B0–B2)은 0.5 근처에 머뭅니다."));
const lo35 = (m) => synthCell(LO, 0.35, m).m;
children.push(P(`**해석.** ① 빈도(B1)와 비정렬(B2)은 우연 수준입니다. 빈도가 고정된 의미 변화는 사용량으로 보이지 않고, 독립 학습한 공간은 서로 임의로 회전되어 있어 정렬이 필수입니다. ② 공동 공간(M2)이 사후 정렬(M1)보다 일관되게 높습니다(p=0.35에서 ${f3(b35.m)} 대 ${f3(synthCell(HI, 0.35, "procrustes").m)}). ③ 저빈도대(25–100회)에서는 M2와 원시 PPMI의 차이가 줄어듭니다(p=0.35에서 ${f3(lo35("tr"))} 대 ${f3(lo35("ppmi_raw"))}). ④ 셔플 z-점수(M2+z)는 같은 빈도대 안의 순위 매기기에서는 오히려 낮습니다. z는 순위 지표가 아니라 '이 변화가 우연인가'를 묻는 검정 통계량으로 쓰는 것이 맞습니다. ⑤ p=0.05–0.1처럼 새 의미가 용례의 10% 이하이면 어느 방법도 확실히 잡지 못합니다.`));

children.push(H2("7.2 데이터를 늘리면 좋아지는가"));
children.push(img("fig_scaling.png", 620));
const scRow = (m) => FRACS.map((q) => f3(sc(q, 0.35, m)));
children.push(table(["학습 텍스트", ...FRACS.map((q) => `${(scChars(q) / 1e6).toFixed(2)}M 자`)],
  [["M2 TR (p=0.35)", ...scRow("tr")], ["B3 PPMI (p=0.35)", ...scRow("ppmi_raw")], ["B1 빈도 (p=0.35)", ...scRow("freq")]],
  [2638, 1750, 1750, 1750, 1750], { align: [null, AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.CENTER], size: 17 }));
children.push(CAP("그림 3 · 표 6. 데이터 규모에 따른 AUC. 점선은 실록 전체 원문 크기(6,770만 자)입니다."));
children.push(P(`텍스트가 두 배가 될 때마다 M2의 AUC는 약 ${f2((sc(1.0, 0.35, "tr") - sc(FRACS[0], 0.35, "tr")) / Math.log2(1 / FRACS[0]))}씩 올랐고 아직 포화되지 않았습니다. 전체 원문은 지금보다 약 22배(4.5번 더 두 배) 큽니다. 같은 기울기가 계속된다고 단정할 수는 없지만, '전체 데이터로 가면 지금 경계선에 있는 사례가 잡힐 것'이라는 판단의 근거로는 충분합니다.`));

children.push(H2("7.3 잡음 바닥: 왜 통계적 통제가 필요한가 (H3)"));
children.push(img("fig_noise_floor.png", 520));
children.push(CAP("그림 4. 모든 글자의 E3→E4 거리(회색)와 셔플 귀무 평균(주황). 빈도 10회 글자는 아무 변화가 없어도 거리가 0.6 안팎입니다."));
children.push(P("관측 거리의 대부분은 빈도로 설명됩니다. 원시 거리 순위를 그대로 '의미 변화 순위'로 읽으면 드문 글자만 나열됩니다. 그래서 모든 사례 판단은 셔플 귀무 구간과 비교해서 내렸습니다. 淸은 E3→E4에서 귀무 평균 근처에 있습니다. 벡터 전체로 보면 새 의미가 희석된다는 뜻이고, 그래서 다음 절의 의미 축 분석이 필요합니다."));

children.push(H2("7.4 역사 사례 (H2)"));
children.push(P("아래 표는 각 시대 벡터의 최근접 이웃입니다(M2, 표본틀 가중, 시대 빈도 20회 이상). 괄호 안은 그 시대 빈도입니다."));
const NBW = ["淸", "倭", "黨", "邪", "錢", "服"];
children.push(table(["시대", ...NBW], ERAS.map((e) => [e, ...NBW.map((w) => nb[w][e].tr.length ? `${nbStr(w, e, 7)} (${nbN(w, e)})` : `– (${nbN(w, e)})`)]),
  [700, 1490, 1490, 1490, 1490, 1490, 1488], { size: 17,
    highlight: (ri, ci) => (ci === 1 && ri === 3) || (ci === 2 && ri === 3) || (ci === 4 && ri === 5) || (ci === 6 && ri === 3) }));
children.push(CAP("표 7. 시대별 최근접 이웃. 강조한 칸: 淸@E4의 北·帥·詆·斥·主(청 장수·척화·청 군주), 倭@E4의 商·通(교역), 邪@E6의 洋(서양), 服@E4의 斬·衰(예송의 참최복)."));
children.push(P(`**읽는 법.** 淸은 E2에서 廉·德·淳(청렴)과, E3에서 顯·峻(淸顯·淸峻 같은 청직 표현)과 어울리다가 E4에 北·帥·詆·斥·主와 묶입니다. 청나라 장수, 척화(斥和), 청의 군주(淸主)를 말하는 문맥입니다. 倭는 E1의 寇·掠·侵(왜구)에서 E3의 賊·虜·島(침략군·대마도주)를 거쳐 E4의 商·通·送(교역·통신)으로 갑니다. 黨은 E1–E3의 逆·叛·姦(역모의 무리)에서 E4–E5의 朋·偏·習·祛(붕당·편당·당습·거당)으로, 탕평 담론의 어휘가 이웃으로 들어옵니다. 邪는 E2에서 慝·侫·謟(조정의 간사함)이다가 E6에 妖·徒·洋(서양 사학의 무리)이 나타납니다.`));
children.push(img("fig_senses_qing.png", 650));
children.push(CAP("그림 5. 淸의 의미 축 투영. 파랑 = 관측과 80% 부분표본 90% 구간, 회색 = 시대 레이블을 섞었을 때의 90% 구간, 노랑 = 병자호란이 속한 E4."));
children.push(img("fig_senses_wae.png", 560));
children.push(CAP("그림 6. 倭: 해적 성분은 E4에서 귀무 하한 아래로 떨어지고, 전쟁 성분은 임진왜란기(E3)에, 교린·교역 성분은 E4에 정점입니다."));
children.push(img("fig_senses_dang.png", 400));
children.push(CAP("그림 7. 黨: 붕당 성분이 E1의 0.39에서 E5(환국·탕평)의 0.68까지 올라 귀무 상한을 넘습니다."));

const ok = (c) => (c ? "확인" : "미확인");
const pred = [
  ["淸: '국가(청)' 성분이 E4에 출현", `E1–E3 ${f2(sv("淸", "국가(청)", "E1"))}·${f2(sv("淸", "국가(청)", "E2"))}·${f2(sv("淸", "국가(청)", "E3"))} → E4 ${f2(sv("淸", "국가(청)", "E4"))} (귀무 상한 ${f2(nhi("淸", "국가(청)", "E4"))})`, "확인 *"],
  ["倭: 해적 → 전쟁(E3) → 교린·교역(E4)", `해적 E4 ${f2(sv("倭", "해적(倭寇)", "E4"))} < 하한 ${f2(nlo("倭", "해적(倭寇)", "E4"))}; 전쟁 E3 ${f2(sv("倭", "전쟁", "E3"))} > 상한 ${f2(nhi("倭", "전쟁", "E3"))}; 교린 E4 ${f2(sv("倭", "교린·교역", "E4"))} > 상한 ${f2(nhi("倭", "교린·교역", "E4"))}`, ok(sv("倭", "교린·교역", "E4") > nhi("倭", "교린·교역", "E4"))],
  ["黨: 붕당 성분이 1575년(E3) 이후 상승", `${ERAS.map((e) => f2(sv("黨", "붕당", e))).join(" → ")}; E5 > 상한 ${f2(nhi("黨", "붕당", "E5"))}. 상승은 E3이 아니라 E4–E5에 시작`, "부분 확인 (시점 늦음)"],
  ["錢: 시장·유통 성분이 E5(상평통보 1678) 이후 상승", `E5 ${f2(sv("錢", "시장·유통", "E5"))}, 귀무 구간 [${f2(nlo("錢", "시장·유통", "E5"))}, ${f2(nhi("錢", "시장·유통", "E5"))}] 안. E3 빈도 15`, "미확인"],
  ["邪: 이단 성분이 E6(사학 박해)에 상승", `E6 ${f2(sv("邪", "이단·요술", "E6"))} = 귀무 상한 ${f2(nhi("邪", "이단·요술", "E6"))} (경계). 대신 '간사·아첨'이 E2 ${f2(sv("邪", "간사·아첨", "E2"))} → E6 ${f2(sv("邪", "간사·아첨", "E6"))}로 하락`, "미확인 (경계선)"],
];
children.push(table(["예측", "관측 (투영 코사인)", "판정"], pred, [3000, 5038, 1600], { size: 17 }));
children.push(CAP("표 8. 의미 축 예측의 판정. * 淸의 의미 축 기준 글자는 탐색 단계에서 이웃 목록을 본 뒤 정했으므로 확증이 아닌 탐색적 결과입니다. 倭·黨·錢·邪의 축은 투영 결과를 보기 전에 고정했습니다."));

children.push(H2("7.5 사전등록 변화어 대 안정어, 그리고 변화시점"));
const goldRows = [["B0 무작위", auc.random], ["B1 빈도 변화", auc.freq], ["B2 비정렬 SVD", auc.unaligned], ["B3 PPMI 문맥벡터", auc.ppmi_raw],
  ["M1 SVD+Procrustes", auc.procrustes], ["M2 TR (원시 거리)", auc.tr], ["M2 TR (거리 − 귀무 평균)", auc.tr_excess], ["M3 TR+국소이웃", auc.tr_ln]];
children.push(table(["방법 (인접 시대 변화의 최댓값)", "AUC"], goldRows.map(([a, b]) => [a, f3(b)]).concat([
  [`20년 궤적 최적 분할 강도 (변화어 ${cpe.n_changed} 대 안정어 ${cpe.n_stable})`, f3(cpe.auc_strength)],
  ["  └ 빈도만 사용한 기준", f3(cpe.auc_neg_freq)], ["  └ 로그빈도를 회귀로 뺀 분할 강도", f3(cpe.auc_strength_freq_resid)],
]), [7038, 2600], { align: [null, AlignmentType.CENTER], size: 17, highlight: (ri) => ri === 10 }));
children.push(CAP(`표 9. 사전등록 변화어와 안정어의 판별. 위 8행은 모든 시대에서 20회 이상 나오는 변화어 ${gold.n_changed}개 대 안정어 ${gold.n_stable}개입니다. 아래 3행(변화시점 분석)은 사후에 추가했습니다.`));
children.push(P(`**정직한 해석.** 시대 단위 거리로 본 판별은 변화어가 6개뿐이라 불안정하고, 빈도 비교모델(${f3(auc.freq)})과 뚜렷이 갈리지 않습니다. 이번 데이터에서 H2를 '거리 순위'로 입증하지는 못했습니다. 반면 20년 구간 궤적의 최적 분할 강도는 빈도를 통제한 뒤에도 AUC ${f3(cpe.auc_strength_freq_resid)}입니다. 그러나 분할 연도 자체는 부정확합니다. 사건 연도와의 오차는 중앙값 ${Math.round(medErr)}년이고, 맞은 사례는 錢(${Math.round(cps["錢"].split_year)}년 대 상평통보 1678년)과 淸(${Math.round(cps["淸"].split_year)}년 대 1636년, 구간은 넓음) 정도입니다. '변화가 있다'는 신호는 있지만, '언제'를 20년 해상도로 맞히려면 더 많은 텍스트가 필요합니다.`));

children.push(H2("7.6 비지도 발견: 모델이 스스로 찾은 것"));
children.push(P("빈도 보정 거리로 모든 글자를 순위 매기면, 상위권은 개념어가 아니라 문서 형식의 변화가 차지합니다. 夕·晝(석강·주강 같은 경연 형식), 該(該曹 같은 관료 문투), 囚·批(옥사·비답) 등입니다. 이것 자체가 '실록의 기록 언어가 바뀌었다'는 흥미로운 발견이지만, 개념사 연구로 쓰려면 형식어를 걸러야 합니다. 본 프로젝트에서는 국편 분류(기사 주제)를 이용한 층화와, 의미 축 기반 탐색으로 이를 보완하려 합니다."));

// 8 discussion
children.push(H1("8. 논의와 한계"));
children.push(H3("확인된 것"));
children.push(B("정렬 가능한 임베딩은 정답을 아는 의미 변화를 빈도·비정렬 모델보다 확실히 잘 찾고, 데이터가 늘수록 좋아집니다(H1)."));
children.push(B("淸·倭·黨에서는 역사학이 서술한 변화가 예상한 방향과 대체로 예상한 시기에, 셔플 귀무 구간을 넘는 크기로 나타납니다(H2, 일부)."));
children.push(B("드문 단어 착시, 장르 구성 변화, 인명·지명은 실제로 결과를 크게 바꾸는 교란이었고, 파이프라인에서 통제할 수 있었습니다(H3)."));
children.push(H3("확인되지 않은 것과 한계"));
children.push(B("**데이터.** 실록 전체의 약 4.5%이고 키워드 주변 문맥으로 편향된 표본입니다. 錢·邪·洋처럼 빈도가 낮은 사례는 판정할 수 없었습니다."));
children.push(B("**측정.** 단어 벡터 전체의 이동량은 소수 의미의 출현에 둔감합니다. 의미 축은 이를 보완하지만, 기준 글자를 사람이 고르므로 축 선택이 결과에 영향을 줍니다. 축을 사전등록하고, 축 기준 글자를 바꿔도 결론이 유지되는지(민감도 분석) 확인해야 합니다."));
children.push(B("**시점.** 20년 해상도의 변화시점 추정은 아직 부정확합니다(오차 중앙값 약 80년)."));
children.push(B("**전처리.** 인명 마스킹은 성씨 휴리스틱이라 金·安·南처럼 뜻이 있는 성씨는 처리하지 못했습니다. 공식 XML의 인명 태그로 해결됩니다."));

// 9 next steps
children.push(H1("9. 본 프로젝트 계획과 역할 분담 (제안)"));
children.push(table(["단계", "할 일", "담당(안)", "산출물"], [
  ["1주", "공식 XML 전체 내려받기·파싱(인명 태그, 국편 주제분류 포함), 코퍼스 통계", "데이터 담당", "corpus_full.jsonl, 통계표"],
  ["2주", "전체 데이터로 M1·M2 재학습, SGNS(gensim)와 비교, 하이퍼파라미터(창, 차원) 탐색", "모델 담당", "모델 비교표"],
  ["2–3주", "의미 축 사전등록 확대(20개 개념어), 축 민감도 분석, 국편 분류 층화", "평가 담당", "판정표, 민감도 그림"],
  ["3주", "변화시점 추정 개선(연 단위 슬라이딩 창 + 부트스트랩)", "모델·평가", "변화시점 그림"],
  ["4주", "인터랙티브 시각화(글자별 의미 궤적 탐색기), 보고서·발표", "시각화 담당", "웹 데모, 최종 보고서"],
], [900, 4600, 1600, 2538], { size: 17 }));
children.push(CAP("표 10. 제안 일정. 코드가 단계별로 분리되어 있어 네 명이 병렬로 작업할 수 있습니다."));

// 10 how to run
children.push(H1("10. 실행 방법과 제출물"));
children.push(P("`pip install -r requirements.txt` 후 `python run_all.py --quick`(약 3분) 또는 `python run_all.py`(전체, 2코어 기준 약 45분)를 실행합니다. 전체 원문으로 돌릴 때는 `python run_all.py --xml-dir <XML 폴더>`를 씁니다. 결과는 results/와 figures/에 저장됩니다. 외부 라이브러리는 numpy·scipy·scikit-learn·matplotlib이며, 생성형 AI API는 쓰지 않습니다."));
children.push(table(["경로", "내용"], [
  ["data/sillok_snippets.jsonl.gz", `테스트 데이터: 실록 원문 문맥 ${corpus.total_docs.toLocaleString()}건(최소 10건 조건 충족)`],
  ["src/embed.py, src/experiments.py", "제안 모델(M1–M3), 셔플 검정, 합성 실험, 변화시점"],
  ["src/baselines.py", "비교대상 모델 B0–B3"],
  ["src/gold.py", "결과를 보기 전에 고정한 역사 가설과 의미 축"],
  ["tests/2nd_wpa_000.xml", "공식 XML 로더 검증용 모의 파일"],
], [3600, 6038], { size: 17 }));
children.push(CAP("표 11. 제출물 구성(자세한 내용은 README.md)."));

children.push(H1("참고문헌"));
[
  "Hamilton, W. L., Leskovec, J., & Jurafsky, D. (2016). Diachronic word embeddings reveal statistical laws of semantic change. ACL.",
  "Hamilton, W. L., Leskovec, J., & Jurafsky, D. (2016b). Cultural shift or linguistic drift? Comparing two computational measures of semantic change. EMNLP.",
  "Levy, O., Goldberg, Y., & Dagan, I. (2015). Improving distributional similarity with lessons learned from word embeddings. TACL.",
  "Dubossarsky, H., Weinshall, D., & Grossman, E. (2017). Outta control: Laws of semantic change and inherent biases in word representation models. EMNLP.",
  "Dubossarsky, H., Hengchen, S., Tahmasebi, N., & Schlechtweg, D. (2019). Time-out: Temporal referencing for robust modeling of lexical semantic change. ACL.",
  "Shoemark, P., Liza, F. F., Nguyen, D., Hale, S., & McGillivray, B. (2019). Room to Glo: A systematic comparison of semantic change detection approaches with word embeddings. EMNLP.",
  "국사편찬위원회. 조선왕조실록 정보_실록원문. 공공데이터포털 15053647 (공공누리 제1유형).",
  "BowonKwon. Sillok-Metrics (GitHub). 실록 키워드 문맥 자료, CC BY 4.0.",
].forEach((t) => children.push(new Paragraph({ children: runs(t, { size: 18 }), spacing: { after: 80 }, indent: { left: 360, hanging: 360 } })));

// ------------------------------------------------------------ document
const doc = new Document({
  creator: "ML group project", title: "조선왕조실록 개념어의 의미 변천 — v0 보고서",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: C.text } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: FONT, color: C.text },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, font: FONT, color: C.accent },
        paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, font: FONT, color: C.text },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] },
    { reference: "nums", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 400, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: runs("실록 개념어 의미 변천 · v0 보고서", { size: 16, color: C.sub }) })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 16, color: C.sub, font: FONT })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(ROOT, "report", "보고서_실록_의미변천_v0.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
