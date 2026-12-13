CLEAR
OPTION EXPLICIT
OPTION DEFAULT INTEGER

CONST ColrBG     = RGB(0, 0, 0)
CONST ColrPanel  = RGB(0, 18, 8)
CONST ColrBright = RGB(40, 255, 110)
CONST ColrMid    = RGB(20, 170, 70)
CONST ColrDim    = RGB(10, 85, 35)
CONST ColrErrFg  = RGB(255, 60, 60)
CONST ColrErrBg  = RGB(45, 0, 0)

CONST START_STACK   = 1000
CONST HANDS_PER_LVL = 6
CONST AI_TIME_MS    = 450
CONST NN_SCALE      = 128

DIM profIn(7), profH1(15), oppState(2)
DIM profW1(7, 15), profB1(15)
DIM profW2(15, 2), profB2(2)

DIM memIn(10), memH1(15), memState(3)
DIM memW1(10, 15), memB1(15)
DIM memW2(15, 3), memB2(3)

DIM brainIn(16), brainH1(23), brainState(4)
DIM brainW1(16, 23), brainB1(23)
DIM brainW2(23, 4), brainB2(4)

DIM pfIn(14), pfH1(23), pfOut(3)
DIM pfW1(14, 23), pfB1(23)
DIM pfW2(23, 3), pfB2(3)

DIM postIn(21), postH1(31), postH2(15), postOut(3)
DIM postW1(21, 31), postB1(31)
DIM postW2(31, 15), postB2(15)
DIM postW3(15, 3), postB3(3)

DIM momentum AS FLOAT
DIM sdMem, handAggr, styleShock, memShock, pAggrMoves, aiBarrels, prevWetInt, wetInt, wetDelta, needBrainTick

DIM pfScore52(51, 51)
DIM cardRank(51), cardSuit(51), cardBit(51), straightLut(8191)
DIM deck(51), deckTop, remDeck(51), remCnt
DIM validP0(1127), validP1(1127), validPairCnt
DIM pCard(1), aiCard(1), board(4), boardCnt
DIM pStack, aiStack, pBet, aiBet, pot
DIM dealer, street, curTurn, handNum
DIM blindLvl, sbCur, bbCur
DIM raiseStep, minRaiseTo, sndOk
DIM endK$ LENGTH 8, endAsc
DIM pfAggressor, streetRaises
DIM aiActOut, aiRaiseAmt
DIM logLine$(3) LENGTH 40
DIM cachedHand$ LENGTH 20, cachedBoardCnt

DIM evCards(6), rCnt(14), sCnt(3), rSort(6), fMask(14)
DIM mcSeed, bitMask(51)

CLS ColrBG
FRAMEBUFFER CREATE
FRAMEBUFFER WRITE F

InitTables
InitSound
SUB InitTables
  LOCAL ti, tj, tr, tc, wi, wj, msk, hi, idx1, idx2, sc
  LOCAL pfTable(12, 12)
  FOR ti = 0 TO 51
    bitMask(ti) = 1 << ti
    cardRank(ti) = (ti MOD 13) + 2
    cardSuit(ti) = ti \ 13
    cardBit(ti) = 1 << (ti MOD 13)
  NEXT ti

  FOR msk = 0 TO 8191
    hi = 0
    IF (msk AND &B1000000001111) = &B1000000001111 THEN hi = 5
    FOR tr = 6 TO 14
      IF ((msk >> (tr - 6)) AND 31) = 31 THEN hi = tr
    NEXT tr
    straightLut(msk) = hi
  NEXT msk

  RESTORE PreflopData
  FOR tr = 0 TO 12
    FOR tc = 0 TO 12
      READ pfTable(tr, tc)
    NEXT tc
  NEXT tr

  FOR ti = 0 TO 51
    FOR tj = 0 TO 51
      idx1 = 14 - cardRank(ti)
      idx2 = 14 - cardRank(tj)
      IF idx1 = idx2 THEN
        sc = pfTable(idx1, idx2)
      ELSEIF cardSuit(ti) = cardSuit(tj) THEN
        IF idx1 < idx2 THEN sc = pfTable(idx1, idx2) ELSE sc = pfTable(idx2, idx1)
      ELSE
        IF idx1 > idx2 THEN sc = pfTable(idx1, idx2) ELSE sc = pfTable(idx2, idx1)
      ENDIF
      pfScore52(ti, tj) = sc
    NEXT tj
  NEXT ti

  RESTORE ProfilerNNData
  FOR wi = 0 TO 7 : FOR wj = 0 TO 15 : READ profW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 15 : READ profB1(wj) : NEXT wj
  FOR wi = 0 TO 15 : FOR wj = 0 TO 2 : READ profW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 2 : READ profB2(wj) : NEXT wj

  RESTORE MemoryNNData
  FOR wi = 0 TO 10 : FOR wj = 0 TO 15 : READ memW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 15 : READ memB1(wj) : NEXT wj
  FOR wi = 0 TO 15 : FOR wj = 0 TO 3 : READ memW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ memB2(wj) : NEXT wj

  RESTORE BrainNNData
  FOR wi = 0 TO 16 : FOR wj = 0 TO 23 : READ brainW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 23 : READ brainB1(wj) : NEXT wj
  FOR wi = 0 TO 23 : FOR wj = 0 TO 4 : READ brainW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 4 : READ brainB2(wj) : NEXT wj

  RESTORE PreflopNNData
  FOR wi = 0 TO 14 : FOR wj = 0 TO 23 : READ pfW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 23 : READ pfB1(wj) : NEXT wj
  FOR wi = 0 TO 23 : FOR wj = 0 TO 3 : READ pfW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ pfB2(wj) : NEXT wj

  RESTORE PostflopNNData
  FOR wi = 0 TO 21 : FOR wj = 0 TO 31 : READ postW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 31 : READ postB1(wj) : NEXT wj
  FOR wi = 0 TO 31 : FOR wj = 0 TO 15 : READ postW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 15 : READ postB2(wj) : NEXT wj
  FOR wi = 0 TO 15 : FOR wj = 0 TO 3 : READ postW3(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ postB3(wj) : NEXT wj

  RANDOMIZE TIMER
  mcSeed = (INT(TIMER) AND 2147483647) OR 104729
END SUB
SUB InitSound
  sndOk = 0
  ON ERROR SKIP 1
  PLAY STOP
  ON ERROR SKIP 1
  PLAY BBC ENVELOPE 1, 1, 0,0,0, 0,0,0, 127, -35, 0, -127, 60, 0
  IF MM.ERRNO = 0 THEN
    ON ERROR SKIP 1
    PLAY BBC ENVELOPE 2, 1, 0,0,0, 0,0,0, 127, -15, 0, -127, 40, 0
    ON ERROR SKIP 1
    PLAY BBC ENVELOPE 3, 1, 0,0,0, 0,0,0, 95, -55, -25, -127, 30, 0
    ON ERROR SKIP 1
    PLAY VOLUME 85, 85
    sndOk = 1
  ENDIF
END SUB

FUNCTION FloorDiv(num, den)
  IF num >= 0 THEN
    FloorDiv = num \ den
  ELSE
    FloorDiv = (num - den + 1) \ den
  ENDIF
END FUNCTION

SUB ExitGame
  PLAY STOP
  FRAMEBUFFER CLOSE
  CLS ColrBG
  PAUSE 150
  RUN "explorer.bas"
END SUB

SUB PlaySfx(sfxId)
  IF sndOk = 0 THEN EXIT SUB
  ON ERROR SKIP 99
  SELECT CASE sfxId
    CASE 0
      PLAY BBC SOUND &H10, 3, 4, 1
    CASE 1
      PLAY BBC SOUND &H11, 1, 180, 2
      PLAY BBC SOUND 2, 1, 220, 2
    CASE 2
      PLAY BBC SOUND &H10, 3, 5, 1
      PLAY BBC SOUND &H11, 2, 140, 1
    CASE 3
      PLAY BBC SOUND &H10, 3, 7, 2
    CASE 4
      PLAY BBC SOUND &H12, 2, 130, 3
      PLAY BBC SOUND 2, 2, 165, 3
      PLAY BBC SOUND 3, 2, 195, 5
    CASE 5
      PLAY BBC SOUND &H12, 2, 95, 4
      PLAY BBC SOUND 2, 2, 75, 6
  END SELECT
  ON ERROR ABORT
END SUB

SUB AddLog(msg$)
  LOCAL li
  FOR li = 0 TO 2
    logLine$(li) = logLine$(li + 1)
  NEXT li
  logLine$(3) = LEFT$(msg$, 36)
END SUB

SUB ShuffleDeck
  LOCAL si, sj, stmp
  FOR si = 0 TO 51 : deck(si) = si : NEXT si
  FOR si = 51 TO 1 STEP -1
    mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
    sj = (mcSeed >> 8) MOD (si + 1)
    stmp = deck(si) : deck(si) = deck(sj) : deck(sj) = stmp
  NEXT si
  deckTop = 0
END SUB

FUNCTION TakeCard()
  TakeCard = deck(deckTop)
  deckTop = deckTop + 1
END FUNCTION

SUB EvalHand(c1, c2, bCnt, scoreOut AS FLOAT, nameOut$)
  LOCAL n, ei, ej, er, es
  LOCAL flushSuit, straightHi, strFlushHi
  LOCAL quadR, tripR1, tripR2, pairR1, pairR2, runLen, etmp
  LOCAL k1, k2, k3, k4, k5, fCnt

  evCards(0) = c1 : evCards(1) = c2
  FOR ei = 0 TO bCnt - 1 : evCards(2 + ei) = board(ei) : NEXT ei
  n = 2 + bCnt

  MATH SET 0, rCnt()
  MATH SET 0, sCnt()

  FOR ei = 0 TO n - 1
    er = cardRank(evCards(ei))
    es = cardSuit(evCards(ei))
    rCnt(er) = rCnt(er) + 1
    sCnt(es) = sCnt(es) + 1
  NEXT ei

  flushSuit = -1
  FOR es = 0 TO 3
    IF sCnt(es) >= 5 THEN flushSuit = es : EXIT FOR
  NEXT es

  strFlushHi = 0
  IF flushSuit >= 0 THEN
    MATH SET 0, fMask()
    FOR ei = 0 TO n - 1
      IF cardSuit(evCards(ei)) = flushSuit THEN
        er = cardRank(evCards(ei))
        fMask(er) = 1
        IF er = 14 THEN fMask(1) = 1
      ENDIF
    NEXT ei
    runLen = 0
    FOR er = 1 TO 14
      IF fMask(er) = 1 THEN
        runLen = runLen + 1
        IF runLen >= 5 THEN strFlushHi = er
      ELSE
        runLen = 0
      ENDIF
    NEXT er
  ENDIF

  IF strFlushHi > 0 THEN
    scoreOut = 8000000.0 + strFlushHi * 1000.0
    IF strFlushHi = 14 THEN nameOut$ = "RL FLUSH" ELSE nameOut$ = "STR FLUSH"
    EXIT SUB
  ENDIF

  quadR = 0 : tripR1 = 0 : tripR2 = 0 : pairR1 = 0 : pairR2 = 0
  FOR er = 14 TO 2 STEP -1
    IF rCnt(er) = 4 THEN
      quadR = er
    ELSEIF rCnt(er) = 3 THEN
      IF tripR1 = 0 THEN
        tripR1 = er
      ELSEIF tripR2 = 0 THEN
        tripR2 = er
      ENDIF
    ELSEIF rCnt(er) = 2 THEN
      IF pairR1 = 0 THEN
        pairR1 = er
      ELSEIF pairR2 = 0 THEN
        pairR2 = er
      ENDIF
    ENDIF
  NEXT er

  IF quadR > 0 THEN
    k1 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> quadR AND rCnt(er) > 0 THEN k1 = er : EXIT FOR
    NEXT er
    scoreOut = 7000000.0 + quadR * 1000.0 + k1
    nameOut$ = "4 OF A KIND"
    EXIT SUB
  ENDIF

  IF tripR1 > 0 AND (tripR2 > 0 OR pairR1 > 0) THEN
    k1 = MAX(tripR2, pairR1)
    scoreOut = 6000000.0 + tripR1 * 1000.0 + k1
    nameOut$ = "FULL HOUSE"
    EXIT SUB
  ENDIF

  IF flushSuit >= 0 THEN
    fCnt = 0
    FOR ei = 0 TO n - 1
      IF cardSuit(evCards(ei)) = flushSuit THEN
        rSort(fCnt) = cardRank(evCards(ei))
        fCnt = fCnt + 1
      ENDIF
    NEXT ei
    FOR ei = 0 TO fCnt - 2
      FOR ej = ei + 1 TO fCnt - 1
        IF rSort(ej) > rSort(ei) THEN etmp = rSort(ei) : rSort(ei) = rSort(ej) : rSort(ej) = etmp
      NEXT ej
    NEXT ei
    scoreOut = 5000000.0 + rSort(0) * 50000.0 + rSort(1) * 3000.0 + rSort(2) * 200.0 + rSort(3) * 14.0 + rSort(4)
    nameOut$ = "FLUSH"
    EXIT SUB
  ENDIF

  straightHi = 0
  runLen = 0
  FOR er = 1 TO 14
    IF (er = 1 AND rCnt(14) > 0) OR (er >= 2 AND rCnt(er) > 0) THEN
      runLen = runLen + 1
      IF runLen >= 5 THEN straightHi = er
    ELSE
      runLen = 0
    ENDIF
  NEXT er

  IF straightHi > 0 THEN
    scoreOut = 4000000.0 + straightHi * 1000.0
    nameOut$ = "STRAIGHT"
    EXIT SUB
  ENDIF

  IF tripR1 > 0 THEN
    k1 = 0 : k2 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> tripR1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
          EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    scoreOut = 3000000.0 + tripR1 * 1000.0 + k1 * 20.0 + k2
    nameOut$ = "3 OF A KIND"
    EXIT SUB
  ENDIF

  IF pairR1 > 0 AND pairR2 > 0 THEN
    k1 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> pairR1 AND er <> pairR2 AND rCnt(er) > 0 THEN k1 = er : EXIT FOR
    NEXT er
    scoreOut = 2000000.0 + pairR1 * 2000.0 + pairR2 * 100.0 + k1
    nameOut$ = "TWO PAIR"
    EXIT SUB
  ENDIF

  IF pairR1 > 0 THEN
    k1 = 0 : k2 = 0 : k3 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> pairR1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
        ELSEIF k3 = 0 THEN
          k3 = er
          EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    scoreOut = 1000000.0 + pairR1 * 5000.0 + k1 * 200.0 + k2 * 15.0 + k3
    nameOut$ = "PAIR"
    EXIT SUB
  ENDIF

  k1 = 0 : k2 = 0 : k3 = 0 : k4 = 0 : k5 = 0
  FOR er = 14 TO 2 STEP -1
    IF rCnt(er) > 0 THEN
      IF k1 = 0 THEN
        k1 = er
      ELSEIF k2 = 0 THEN
        k2 = er
      ELSEIF k3 = 0 THEN
        k3 = er
      ELSEIF k4 = 0 THEN
        k4 = er
      ELSEIF k5 = 0 THEN
        k5 = er
        EXIT FOR
      ENDIF
    ENDIF
  NEXT er
  scoreOut = k1 * 50000.0 + k2 * 3000.0 + k3 * 200.0 + k4 * 14.0 + k5
  nameOut$ = "HIGH CARD"
END SUB
FUNCTION EvalFast7(c0, c1, b0, b1, b2, b3, b4)
  LOCAL s0, s1, s2, s3, m0, m1, m2, m3, rMsk, flMsk, stHi
  LOCAL er, es, rb, qR, t1, t2, p1, p2, k1, k2, k3, k4, k5

  s0 = 0 : s1 = 0 : s2 = 0 : s3 = 0
  m0 = 0 : m1 = 0 : m2 = 0 : m3 = 0
  rMsk = 0
  rCnt(2)=0:rCnt(3)=0:rCnt(4)=0:rCnt(5)=0:rCnt(6)=0:rCnt(7)=0:rCnt(8)=0
  rCnt(9)=0:rCnt(10)=0:rCnt(11)=0:rCnt(12)=0:rCnt(13)=0:rCnt(14)=0

  er = cardRank(c0) : es = cardSuit(c0) : rb = cardBit(c0)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(c1) : es = cardSuit(c1) : rb = cardBit(c1)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b0) : es = cardSuit(b0) : rb = cardBit(b0)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b1) : es = cardSuit(b1) : rb = cardBit(b1)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b2) : es = cardSuit(b2) : rb = cardBit(b2)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b3) : es = cardSuit(b3) : rb = cardBit(b3)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b4) : es = cardSuit(b4) : rb = cardBit(b4)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  flMsk = 0
  IF s0 >= 5 THEN
    flMsk = m0
  ELSEIF s1 >= 5 THEN
    flMsk = m1
  ELSEIF s2 >= 5 THEN
    flMsk = m2
  ELSEIF s3 >= 5 THEN
    flMsk = m3
  ENDIF

  IF flMsk > 0 THEN
    stHi = straightLut(flMsk)
    IF stHi > 0 THEN EvalFast7 = 8000000 + stHi * 1000 : EXIT FUNCTION
    k1 = 0 : k2 = 0 : k3 = 0 : k4 = 0 : k5 = 0
    FOR er = 14 TO 2 STEP -1
      IF (flMsk AND bitMask(er - 2)) <> 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
        ELSEIF k3 = 0 THEN
          k3 = er
        ELSEIF k4 = 0 THEN
          k4 = er
        ELSE
          k5 = er : EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    EvalFast7 = 5000000 + k1 * 50000 + k2 * 3000 + k3 * 200 + k4 * 14 + k5 : EXIT FUNCTION
  ENDIF

  qR = 0 : t1 = 0 : t2 = 0 : p1 = 0 : p2 = 0
  FOR er = 14 TO 2 STEP -1
    es = rCnt(er)
    IF es = 4 THEN
      qR = er
    ELSEIF es = 3 THEN
      IF t1 = 0 THEN t1 = er ELSE IF t2 = 0 THEN t2 = er
    ELSEIF es = 2 THEN
      IF p1 = 0 THEN p1 = er ELSE IF p2 = 0 THEN p2 = er
    ENDIF
  NEXT er

  IF qR > 0 THEN
    FOR er = 14 TO 2 STEP -1
      IF er <> qR AND rCnt(er) > 0 THEN EvalFast7 = 7000000 + qR * 1000 + er : EXIT FUNCTION
    NEXT er
  ENDIF

  IF t1 > 0 AND (t2 > 0 OR p1 > 0) THEN
    EvalFast7 = 6000000 + t1 * 1000 + MAX(t2, p1) : EXIT FUNCTION
  ENDIF

  stHi = straightLut(rMsk)
  IF stHi > 0 THEN EvalFast7 = 4000000 + stHi * 1000 : EXIT FUNCTION

  IF t1 > 0 THEN
    k1 = 0 : k2 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> t1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN k1 = er ELSE k2 = er : EXIT FOR
      ENDIF
    NEXT er
    EvalFast7 = 3000000 + t1 * 1000 + k1 * 20 + k2 : EXIT FUNCTION
  ENDIF

  IF p1 > 0 AND p2 > 0 THEN
    FOR er = 14 TO 2 STEP -1
      IF er <> p1 AND er <> p2 AND rCnt(er) > 0 THEN EvalFast7 = 2000000 + p1 * 2000 + p2 * 100 + er : EXIT FUNCTION
    NEXT er
  ENDIF

  IF p1 > 0 THEN
    k1 = 0 : k2 = 0 : k3 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> p1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
        ELSE
          k3 = er : EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    EvalFast7 = 1000000 + p1 * 5000 + k1 * 200 + k2 * 15 + k3 : EXIT FUNCTION
  ENDIF

  k1 = 0 : k2 = 0 : k3 = 0 : k4 = 0 : k5 = 0
  FOR er = 14 TO 2 STEP -1
    IF rCnt(er) > 0 THEN
      IF k1 = 0 THEN
        k1 = er
      ELSEIF k2 = 0 THEN
        k2 = er
      ELSEIF k3 = 0 THEN
        k3 = er
      ELSEIF k4 = 0 THEN
        k4 = er
      ELSE
        k5 = er : EXIT FOR
      ENDIF
    ENDIF
  NEXT er
  EvalFast7 = k1 * 50000 + k2 * 3000 + k3 * 200 + k4 * 14 + k5
END FUNCTION

FUNCTION CalcMonteCarloEquity() AS FLOAT
  LOCAL usedMask, mi, mj, sims, wins, ties, aiSc, plSc
  LOCAL b0, b1, b2, b3, b4, p0, p1, pIdx, idx3, idx4, deadline
  LOCAL minPfScore, cA, cB

  usedMask = bitMask(aiCard(0)) OR bitMask(aiCard(1))
  FOR mi = 0 TO boardCnt - 1
    usedMask = usedMask OR bitMask(board(mi))
  NEXT mi

  remCnt = 0
  FOR mi = 0 TO 51
    IF (usedMask AND bitMask(mi)) = 0 THEN
      remDeck(remCnt) = mi
      remCnt = remCnt + 1
    ENDIF
  NEXT mi

  minPfScore = 14 + (brainState(3) * 60) \ NN_SCALE
  IF pfAggressor = 0 THEN minPfScore = minPfScore + 8
  IF streetRaises > 0 THEN minPfScore = minPfScore + streetRaises * 10
  IF minPfScore > 82 THEN minPfScore = 82

  validPairCnt = 0
  FOR mi = 0 TO remCnt - 2
    cA = remDeck(mi)
    FOR mj = mi + 1 TO remCnt - 1
      cB = remDeck(mj)
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      IF pfScore52(cA, cB) >= minPfScore OR ((mcSeed >> 16) AND 7) = 0 THEN
        validP0(validPairCnt) = cA
        validP1(validPairCnt) = cB
        validPairCnt = validPairCnt + 1
      ENDIF
    NEXT mj
  NEXT mi

  IF validPairCnt = 0 THEN
    FOR mi = 0 TO remCnt - 2
      FOR mj = mi + 1 TO remCnt - 1
        validP0(validPairCnt) = remDeck(mi)
        validP1(validPairCnt) = remDeck(mj)
        validPairCnt = validPairCnt + 1
      NEXT mj
    NEXT mi
  ENDIF

  b0 = board(0) : b1 = board(1) : b2 = board(2)
  IF boardCnt >= 4 THEN b3 = board(3)
  IF boardCnt >= 5 THEN b4 = board(4)

  sims = 0 : wins = 0 : ties = 0
  deadline = INT(TIMER) + AI_TIME_MS

  DO
    mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
    pIdx = (mcSeed >> 8) MOD validPairCnt
    p0 = validP0(pIdx) : p1 = validP1(pIdx)

    IF boardCnt = 3 THEN
      DO
        mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
        idx3 = (mcSeed >> 8) MOD remCnt
        b3 = remDeck(idx3)
      LOOP WHILE b3 = p0 OR b3 = p1
      DO
        mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
        idx4 = (mcSeed >> 8) MOD remCnt
        b4 = remDeck(idx4)
      LOOP WHILE b4 = p0 OR b4 = p1 OR b4 = b3
    ELSEIF boardCnt = 4 THEN
      DO
        mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
        idx3 = (mcSeed >> 8) MOD remCnt
        b4 = remDeck(idx3)
      LOOP WHILE b4 = p0 OR b4 = p1
    ENDIF

    aiSc = EvalFast7(aiCard(0), aiCard(1), b0, b1, b2, b3, b4)
    plSc = EvalFast7(p0, p1, b0, b1, b2, b3, b4)

    IF aiSc > plSc THEN
      wins = wins + 1
    ELSEIF aiSc = plSc THEN
      ties = ties + 1
    ENDIF

    sims = sims + 1
    IF (sims AND 31) = 0 THEN
      IF TIMER >= deadline THEN EXIT DO
    ENDIF
  LOOP

  IF sims > 0 THEN
    CalcMonteCarloEquity = (wins + ties * 0.5) / sims
  ELSE
    CalcMonteCarloEquity = 0.5
  ENDIF
END FUNCTION
SUB UpdateProfiler(actTypeInt, betToPotInt, facedBetInt, poInt)
  LOCAL wi, wj, acc
  profIn(0) = (street * NN_SCALE) \ 3
  profIn(1) = actTypeInt
  profIn(2) = betToPotInt
  profIn(3) = facedBetInt
  profIn(4) = poInt
  profIn(5) = oppState(0)
  profIn(6) = oppState(1)
  profIn(7) = oppState(2)

  FOR wj = 0 TO 15
    acc = profB1(wj)
    FOR wi = 0 TO 7
      acc = acc + profIn(wi) * profW1(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    profH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 2
    acc = profB2(wj)
    FOR wi = 0 TO 15
      acc = acc + profH1(wi) * profW2(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    oppState(wj) = acc
  NEXT wj
END SUB

SUB UpdateMemory(lastAggrInt, interceptInt, wetDeltaInt)
  LOCAL wi, wj, acc, potBbInt
  potBbInt = MIN(NN_SCALE, (pot * NN_SCALE) \ MAX(1, bbCur * 15))
  memIn(0) = (street * NN_SCALE) \ 3
  memIn(1) = lastAggrInt
  memIn(2) = interceptInt
  memIn(3) = MIN(NN_SCALE, (aiBarrels * NN_SCALE) \ 3)
  memIn(4) = MIN(NN_SCALE, (pAggrMoves * NN_SCALE) \ 3)
  memIn(5) = potBbInt
  memIn(6) = wetDeltaInt
  memIn(7) = memState(0)
  memIn(8) = memState(1)
  memIn(9) = memState(2)
  memIn(10) = memState(3)

  FOR wj = 0 TO 15
    acc = memB1(wj)
    FOR wi = 0 TO 10
      acc = acc + memIn(wi) * memW1(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    acc = memB2(wj)
    FOR wi = 0 TO 15
      acc = acc + memH1(wi) * memW2(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memState(wj) = acc
  NEXT wj
END SUB

SUB UpdateBrain
  LOCAL wi, wj, acc, fStyleShock, fMemShock
  IF styleShock < 35 THEN fStyleShock = 0 ELSE fStyleShock = styleShock
  IF memShock < 35 THEN fMemShock = 0 ELSE fMemShock = memShock

  brainIn(0) = oppState(0)
  brainIn(1) = oppState(1)
  brainIn(2) = oppState(2)
  brainIn(3) = memState(0)
  brainIn(4) = memState(1)
  brainIn(5) = memState(2)
  brainIn(6) = memState(3)
  brainIn(7) = fStyleShock
  brainIn(8) = fMemShock
  brainIn(9) = sdMem
  IF dealer = 1 THEN brainIn(10) = NN_SCALE ELSE brainIn(10) = 0
  brainIn(11) = (street * NN_SCALE) \ 3
  brainIn(12) = brainState(0)
  brainIn(13) = brainState(1)
  brainIn(14) = brainState(2)
  brainIn(15) = brainState(3)
  brainIn(16) = brainState(4)

  FOR wj = 0 TO 23
    acc = brainB1(wj)
    FOR wi = 0 TO 16
      acc = acc + brainIn(wi) * brainW1(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 4
    acc = brainB2(wj)
    FOR wi = 0 TO 23
      acc = acc + brainH1(wi) * brainW2(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainState(wj) = acc
  NEXT wj
  styleShock = 0
  memShock = 0
  wetDelta = 0
  needBrainTick = 0
END SUB

SUB CalcBoardWetness
  LOCAL wi, cTmp, rBit, kRun
  LOCAL bSuit(3), bRank(14), brMsk
  MATH SET 0, bSuit()
  MATH SET 0, bRank()
  wetInt = 0
  brMsk = 0
  FOR wi = 0 TO boardCnt - 1
    cTmp = board(wi)
    bSuit(cardSuit(cTmp)) = bSuit(cardSuit(cTmp)) + 1
    bRank(cardRank(cTmp)) = bRank(cardRank(cTmp)) + 1
    brMsk = brMsk OR cardBit(cTmp)
  NEXT wi
  IF bSuit(0) >= 3 OR bSuit(1) >= 3 OR bSuit(2) >= 3 OR bSuit(3) >= 3 THEN
    wetInt = wetInt + 58
  ELSEIF bSuit(0) = 2 OR bSuit(1) = 2 OR bSuit(2) = 2 OR bSuit(3) = 2 THEN
    wetInt = wetInt + 26
  ENDIF
  FOR wi = 2 TO 14
    IF bRank(wi) >= 2 THEN wetInt = wetInt + 32 : EXIT FOR
  NEXT wi
  FOR wi = 0 TO 9
    rBit = (brMsk >> wi) AND 15
    kRun = (rBit AND 1) + ((rBit >> 1) AND 1) + ((rBit >> 2) AND 1) + ((rBit >> 3) AND 1)
    IF kRun >= 3 THEN wetInt = wetInt + 38 : EXIT FOR
  NEXT wi
  IF wetInt > NN_SCALE THEN wetInt = NN_SCALE

  wetDelta = MAX(0, wetInt - prevWetInt)
  prevWetInt = wetInt
  IF wetDelta >= 38 THEN memShock = MAX(memShock, MIN(NN_SCALE, wetDelta * 2))
END SUB
SUB DecideAIAction
  LOCAL toCall, effStack, wi, wj, acc, targetBet, bestAct, canRaise
  LOCAL eqInt, poInt, sprInt, bbLeftInt, drawInt, momInt, bestVal, sizeMult AS FLOAT
  LOCAL dSuit(3), rMsk, cTmp, rBit, kRun
  MATH SET 0, dSuit()
  toCall = pBet - aiBet
  IF toCall < 0 THEN toCall = 0
  effStack = MIN(aiStack, pStack + toCall)
  IF pot + toCall > 0 THEN poInt = (toCall * NN_SCALE) \ (pot + toCall) ELSE poInt = 0
  IF pot > 0 THEN
    sprInt = (effStack * NN_SCALE) \ (pot * 10)
    IF sprInt > NN_SCALE THEN sprInt = NN_SCALE
  ELSE
    sprInt = NN_SCALE
  ENDIF
  bbLeftInt = (effStack * NN_SCALE) \ (bbCur * 25)
  IF bbLeftInt > NN_SCALE THEN bbLeftInt = NN_SCALE
  momInt = INT(momentum * NN_SCALE)

  canRaise = 0
  IF effStack > toCall AND pStack > 0 THEN canRaise = 1

  IF street = 0 THEN
    IF needBrainTick = 1 THEN UpdateBrain
    eqInt = (pfScore52(aiCard(0), aiCard(1)) * NN_SCALE) \ 100
    pfIn(0) = eqInt
    IF dealer = 1 THEN pfIn(1) = NN_SCALE ELSE pfIn(1) = 0
    pfIn(2) = bbLeftInt
    pfIn(3) = poInt
    pfIn(4) = (MIN(streetRaises, 3) * NN_SCALE) \ 3
    pfIn(5) = momInt
    pfIn(6) = memState(3)
    pfIn(7) = oppState(0)
    pfIn(8) = oppState(1)
    pfIn(9) = oppState(2)
    pfIn(10) = brainState(0)
    pfIn(11) = brainState(1)
    pfIn(12) = brainState(2)
    pfIn(13) = brainState(3)
    pfIn(14) = brainState(4)

    FOR wj = 0 TO 23
      acc = pfB1(wj)
      FOR wi = 0 TO 14
        acc = acc + pfIn(wi) * pfW1(wi, wj)
      NEXT wi
      acc = FloorDiv(acc, NN_SCALE)
      IF acc < 0 THEN acc = 0
      IF acc > NN_SCALE THEN acc = NN_SCALE
      pfH1(wj) = acc
    NEXT wj

    FOR wj = 0 TO 3
      acc = pfB2(wj)
      FOR wi = 0 TO 23
        acc = acc + pfH1(wi) * pfW2(wi, wj)
      NEXT wi
      pfOut(wj) = acc
    NEXT wj

    IF toCall = 0 THEN
      bestAct = 1
      bestVal = pfOut(1)
    ELSE
      bestAct = 0
      bestVal = pfOut(0)
      IF pfOut(1) > bestVal THEN bestAct = 1 : bestVal = pfOut(1)
    ENDIF

    IF canRaise = 1 THEN
      IF effStack > toCall + INT(bbCur * 1.5) THEN
        IF pfOut(2) > bestVal THEN bestAct = 2 : bestVal = pfOut(2)
      ENDIF
      IF pfOut(3) > bestVal THEN bestAct = 3 : bestVal = pfOut(3)
    ENDIF

    IF bestAct = 0 THEN
      aiActOut = 0 : aiRaiseAmt = 0 : EXIT SUB
    ELSEIF bestAct = 1 THEN
      aiActOut = 1 : aiRaiseAmt = 0 : EXIT SUB
    ELSEIF bestAct = 2 THEN
      targetBet = MAX(INT(bbCur * 2.5), pBet + INT((pot + toCall) * 0.85))
    ELSE
      targetBet = aiBet + effStack
    ENDIF

    IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
    targetBet = ((targetBet + 5) \ 10) * 10
    IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
    IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
    aiRaiseAmt = targetBet - aiBet
    IF aiRaiseAmt > toCall THEN
      aiActOut = 2
    ELSE
      aiActOut = 1
      aiRaiseAmt = 0
    ENDIF
    EXIT SUB
  ENDIF

  drawInt = 0
  IF street = 1 OR street = 2 THEN
    rMsk = 0
    FOR wi = 0 TO 1
      cTmp = aiCard(wi)
      dSuit(cardSuit(cTmp)) = dSuit(cardSuit(cTmp)) + 1
      rMsk = rMsk OR cardBit(cTmp)
    NEXT wi
    FOR wi = 0 TO boardCnt - 1
      cTmp = board(wi)
      dSuit(cardSuit(cTmp)) = dSuit(cardSuit(cTmp)) + 1
      rMsk = rMsk OR cardBit(cTmp)
    NEXT wi
    IF dSuit(0) = 4 OR dSuit(1) = 4 OR dSuit(2) = 4 OR dSuit(3) = 4 THEN drawInt = 20
    rMsk = (rMsk << 1) OR ((rMsk >> 12) AND 1)
    FOR wi = 0 TO 9
      rBit = (rMsk >> wi) AND 31
      kRun = (rBit AND 1) + ((rBit >> 1) AND 1) + ((rBit >> 2) AND 1) + ((rBit >> 3) AND 1) + ((rBit >> 4) AND 1)
      IF kRun = 4 THEN
        IF ((rBit AND 15) = 15) OR (((rBit >> 1) AND 15) = 15) THEN
          drawInt = drawInt + 15
        ELSE
          drawInt = drawInt + 8
        ENDIF
        EXIT FOR
      ENDIF
    NEXT wi
  ENDIF

  IF needBrainTick = 1 THEN
    UpdateMemory 64, 0, wetDelta
    UpdateBrain
  ENDIF

  eqInt = INT(CalcMonteCarloEquity() * NN_SCALE)

  postIn(0) = eqInt
  postIn(1) = drawInt
  postIn(2) = wetInt
  postIn(3) = poInt
  postIn(4) = sprInt
  postIn(5) = (street * NN_SCALE) \ 3
  IF pfAggressor = 1 THEN postIn(6) = NN_SCALE ELSE postIn(6) = 0
  postIn(7) = (MIN(streetRaises, 3) * NN_SCALE) \ 3
  postIn(8) = momInt
  IF dealer = 1 THEN postIn(9) = NN_SCALE ELSE postIn(9) = 0
  postIn(10) = oppState(0)
  postIn(11) = oppState(1)
  postIn(12) = oppState(2)
  postIn(13) = memState(0)
  postIn(14) = memState(1)
  postIn(15) = memState(2)
  postIn(16) = memState(3)
  postIn(17) = brainState(0)
  postIn(18) = brainState(1)
  postIn(19) = brainState(2)
  postIn(20) = brainState(3)
  postIn(21) = brainState(4)

  FOR wj = 0 TO 31
    acc = postB1(wj)
    FOR wi = 0 TO 21
      acc = acc + postIn(wi) * postW1(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 15
    acc = postB2(wj)
    FOR wi = 0 TO 31
      acc = acc + postH1(wi) * postW2(wi, wj)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH2(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    acc = postB3(wj)
    FOR wi = 0 TO 15
      acc = acc + postH2(wi) * postW3(wi, wj)
    NEXT wi
    postOut(wj) = acc
  NEXT wj

  IF toCall = 0 THEN
    bestAct = 1
    bestVal = postOut(1)
  ELSE
    bestAct = 0
    bestVal = postOut(0)
    IF postOut(1) > bestVal THEN bestAct = 1 : bestVal = postOut(1)
  ENDIF

  IF canRaise = 1 THEN
    IF postOut(2) > bestVal THEN bestAct = 2 : bestVal = postOut(2)
    IF postOut(3) > bestVal THEN bestAct = 3 : bestVal = postOut(3)
  ENDIF

  IF bestAct = 0 THEN
    aiActOut = 0 : aiRaiseAmt = 0 : EXIT SUB
  ELSEIF bestAct = 1 THEN
    aiActOut = 1 : aiRaiseAmt = 0 : EXIT SUB
  ELSEIF bestAct = 2 THEN
    IF toCall = 0 THEN
      sizeMult = 0.33 + (wetInt / 128.0) * 0.33
      targetBet = INT(pot * sizeMult)
    ELSE
      targetBet = pBet * 2 + INT((pot + toCall) * 0.35)
    ENDIF
  ELSE
    targetBet = pBet + INT((pot + toCall) * 1.00)
  ENDIF

  IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
  targetBet = ((targetBet + 5) \ 10) * 10
  IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
  IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
  aiRaiseAmt = targetBet - aiBet
  IF aiRaiseAmt > toCall THEN
    aiActOut = 2
  ELSE
    aiActOut = 1
    aiRaiseAmt = 0
  ENDIF
END SUB
SUB DrawCard(cx, cy, cVal, faceUp)
  LOCAL cr, cs, ccol, bgCol, rStr$ LENGTH 4

  RBOX cx, cy, 36, 48, 4, ColrBright, ColrBG

  IF faceUp = 0 THEN
    RBOX cx + 3, cy + 3, 30, 42, 2, ColrDim, ColrPanel
    BOX cx + 6, cy + 6, 24, 36, 1, ColrDim
    LINE cx + 18, cy + 10, cx + 26, cy + 24, 1, ColrMid
    LINE cx + 26, cy + 24, cx + 18, cy + 38, 1, ColrMid
    LINE cx + 18, cy + 38, cx + 10, cy + 24, 1, ColrMid
    LINE cx + 10, cy + 24, cx + 18, cy + 10, 1, ColrMid
    CIRCLE cx + 18, cy + 24, 2, 1, 1, ColrBright, ColrBright
    EXIT SUB
  ENDIF

  RBOX cx + 1, cy + 1, 34, 46, 3, ColrPanel, ColrPanel
  cr = cardRank(cVal)
  cs = cardSuit(cVal)

  SELECT CASE cr
    CASE 10 : rStr$ = "10"
    CASE 11 : rStr$ = "J"
    CASE 12 : rStr$ = "Q"
    CASE 13 : rStr$ = "K"
    CASE 14 : rStr$ = "A"
    CASE ELSE : rStr$ = STR$(cr)
  END SELECT

  IF cs = 0 OR cs = 1 THEN
    ccol = ColrBright
  ELSE
    ccol = ColrErrFg
  ENDIF
  bgCol = ColrPanel

  TEXT cx + 4, cy + 4, rStr$, "LT", 1, 1, ccol, bgCol
  TEXT cx + 32, cy + 44, rStr$, "RB", 1, 1, ccol, bgCol

  DrawSuitIcon cx + 8, cy + 17, cs, ccol, 0
  DrawSuitIcon cx + 18, cy + 25, cs, ccol, 1
END SUB

SUB DrawSuitIcon(sx, sy, sId, scol, isLarge)
  IF isLarge = 0 THEN
    SELECT CASE sId
      CASE 0
        PIXEL sx, sy - 3, scol
        LINE sx - 1, sy - 2, sx + 1, sy - 2, 1, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        PIXEL sx - 1, sy + 1, scol : PIXEL sx + 1, sy + 1, scol
        LINE sx - 1, sy + 2, sx + 1, sy + 2, 1, scol
      CASE 1
        LINE sx - 1, sy - 3, sx + 1, sy - 3, 1, scol
        PIXEL sx, sy - 2, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        PIXEL sx, sy + 1, scol
        LINE sx - 1, sy + 2, sx + 1, sy + 2, 1, scol
      CASE 2
        PIXEL sx - 1, sy - 2, scol : PIXEL sx + 1, sy - 2, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        LINE sx - 1, sy + 1, sx + 1, sy + 1, 1, scol
        PIXEL sx, sy + 2, scol
      CASE 3
        PIXEL sx, sy - 3, scol
        LINE sx - 1, sy - 2, sx + 1, sy - 2, 1, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        LINE sx - 1, sy + 1, sx + 1, sy + 1, 1, scol
        PIXEL sx, sy + 2, scol
    END SELECT
  ELSE
    SELECT CASE sId
      CASE 0
        PIXEL sx, sy - 6, scol
        LINE sx - 1, sy - 5, sx + 1, sy - 5, 1, scol
        LINE sx - 2, sy - 4, sx + 2, sy - 4, 1, scol
        LINE sx - 3, sy - 3, sx + 3, sy - 3, 1, scol
        LINE sx - 4, sy - 2, sx + 4, sy - 2, 1, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 5, sy, sx + 5, sy, 1, scol
        LINE sx - 5, sy + 1, sx + 5, sy + 1, 1, scol
        LINE sx - 4, sy + 2, sx - 1, sy + 2, 1, scol : LINE sx + 1, sy + 2, sx + 4, sy + 2, 1, scol
        PIXEL sx, sy + 2, scol
        LINE sx - 3, sy + 3, sx - 2, sy + 3, 1, scol : LINE sx + 2, sy + 3, sx + 3, sy + 3, 1, scol
        PIXEL sx, sy + 3, scol
        LINE sx - 1, sy + 4, sx + 1, sy + 4, 1, scol
        LINE sx - 2, sy + 5, sx + 2, sy + 5, 1, scol
        LINE sx - 3, sy + 6, sx + 3, sy + 6, 1, scol
      CASE 1
        LINE sx - 1, sy - 6, sx + 1, sy - 6, 1, scol
        LINE sx - 2, sy - 5, sx + 2, sy - 5, 1, scol
        LINE sx - 2, sy - 4, sx + 2, sy - 4, 1, scol
        LINE sx - 1, sy - 3, sx + 1, sy - 3, 1, scol
        LINE sx - 4, sy - 2, sx - 2, sy - 2, 1, scol : LINE sx + 2, sy - 2, sx + 4, sy - 2, 1, scol
        PIXEL sx, sy - 2, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 5, sy, sx + 5, sy, 1, scol
        LINE sx - 5, sy + 1, sx + 5, sy + 1, 1, scol
        LINE sx - 4, sy + 2, sx - 2, sy + 2, 1, scol : LINE sx + 2, sy + 2, sx + 4, sy + 2, 1, scol
        PIXEL sx, sy + 2, scol
        PIXEL sx, sy + 3, scol
        LINE sx - 1, sy + 4, sx + 1, sy + 4, 1, scol
        LINE sx - 2, sy + 5, sx + 2, sy + 5, 1, scol
        LINE sx - 3, sy + 6, sx + 3, sy + 6, 1, scol
      CASE 2
        LINE sx - 3, sy - 5, sx - 2, sy - 5, 1, scol : LINE sx + 2, sy - 5, sx + 3, sy - 5, 1, scol
        LINE sx - 4, sy - 4, sx - 1, sy - 4, 1, scol : LINE sx + 1, sy - 4, sx + 4, sy - 4, 1, scol
        LINE sx - 5, sy - 3, sx + 5, sy - 3, 1, scol
        LINE sx - 5, sy - 2, sx + 5, sy - 2, 1, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 4, sy, sx + 4, sy, 1, scol
        LINE sx - 3, sy + 1, sx + 3, sy + 1, 1, scol
        LINE sx - 2, sy + 2, sx + 2, sy + 2, 1, scol
        LINE sx - 1, sy + 3, sx + 1, sy + 3, 1, scol
        PIXEL sx, sy + 4, scol
      CASE 3
        PIXEL sx, sy - 6, scol
        LINE sx - 1, sy - 5, sx + 1, sy - 5, 1, scol
        LINE sx - 2, sy - 4, sx + 2, sy - 4, 1, scol
        LINE sx - 3, sy - 3, sx + 3, sy - 3, 1, scol
        LINE sx - 4, sy - 2, sx + 4, sy - 2, 1, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 5, sy, sx + 5, sy, 1, scol
        LINE sx - 4, sy + 1, sx + 4, sy + 1, 1, scol
        LINE sx - 3, sy + 2, sx + 3, sy + 2, 1, scol
        LINE sx - 2, sy + 3, sx + 2, sy + 3, 1, scol
        LINE sx - 1, sy + 4, sx + 1, sy + 4, 1, scol
        PIXEL sx, sy + 5, scol
    END SELECT
  ENDIF
END SUB
SUB DrawStatusBar(statusMsg$)
  RBOX 6, 282, 308, 32, 5, ColrBright, ColrPanel
  TEXT 160, 298, statusMsg$, "CM", 1, 1, ColrBright, ColrPanel
END SUB

SUB DrawTable(showAI, statusMsg$, pVis, aiVis)
  LOCAL ti, tsc AS FLOAT
  CLS ColrBG
  BOX 0, 0, 320, 320, 1, ColrDim, ColrBG
  BOX 0, 0, 320, 18, 0, ColrMid, ColrMid
  TEXT 8, 9, "> PICOCALC_PKR // GAME.SYS", "LM", 1, 1, ColrBG, ColrMid
  TEXT 312, 9, "[ESC] EXIT", "RM", 1, 1, ColrBG, ColrMid

  RBOX 6, 22, 308, 56, 5, ColrDim, ColrPanel
  TEXT 14, 32, "AI_BOT", "LM", 1, 1, ColrErrFg, ColrPanel
  IF dealer = 1 THEN
    CIRCLE 72, 32, 8, 1, 1, ColrBright, ColrBG
    CIRCLE 72, 32, 6, 1, 1, ColrMid
    TEXT 72, 32, "D", "CM", 1, 1, ColrBright, ColrBG
  ENDIF
  TEXT 14, 48, "STK: $" + STR$(aiStack), "LM", 1, 1, ColrBright, ColrPanel
  IF aiBet > 0 THEN TEXT 14, 64, "BET: $" + STR$(aiBet), "LM", 1, 1, ColrMid, ColrPanel

  IF aiVis >= 1 THEN DrawCard 228, 26, aiCard(0), showAI ELSE RBOX 228, 26, 36, 48, 4, ColrDim, ColrBG
  IF aiVis >= 2 THEN DrawCard 270, 26, aiCard(1), showAI ELSE RBOX 270, 26, 36, 48, 4, ColrDim, ColrBG

  RBOX 6, 82, 308, 76, 14, ColrMid, ColrPanel
  RBOX 10, 85, 300, 70, 11, ColrDim, ColrBG
  TEXT 160, 93, "POT:$" + STR$(pot) + " [L" + STR$(blindLvl) + " " + STR$(sbCur) + "/" + STR$(bbCur) + " #" + STR$(handNum) + "]", "CM", 1, 1, ColrBright, ColrBG

  RBOX 16, 103, 36, 48, 4, ColrMid, ColrPanel
  RBOX 19, 106, 30, 42, 2, ColrDim, ColrBG
  LINE 27, 112, 41, 142, 1, ColrDim
  LINE 41, 112, 27, 142, 1, ColrDim

  FOR ti = 0 TO 4
    IF ti < boardCnt THEN
      DrawCard 64 + ti * 41, 103, board(ti), 1
    ELSE
      RBOX 64 + ti * 41, 103, 36, 48, 4, ColrDim, ColrBG
    ENDIF
  NEXT ti

  RBOX 6, 162, 308, 56, 5, ColrDim, ColrPanel
  TEXT 14, 172, "PLAYER", "LM", 1, 1, ColrBright, ColrPanel
  IF dealer = 0 THEN
    CIRCLE 72, 172, 8, 1, 1, ColrBright, ColrBG
    CIRCLE 72, 172, 6, 1, 1, ColrMid
    TEXT 72, 172, "D", "CM", 1, 1, ColrBright, ColrBG
  ENDIF
  TEXT 14, 188, "STK: $" + STR$(pStack), "LM", 1, 1, ColrBright, ColrPanel
  IF pBet > 0 THEN TEXT 14, 204, "BET: $" + STR$(pBet), "LM", 1, 1, ColrMid, ColrPanel

  IF pVis >= 1 THEN DrawCard 228, 166, pCard(0), 1 ELSE RBOX 228, 166, 36, 48, 4, ColrDim, ColrBG
  IF pVis >= 2 THEN DrawCard 270, 166, pCard(1), 1 ELSE RBOX 270, 166, 36, 48, 4, ColrDim, ColrBG

  RBOX 118, 166, 102, 28, 3, ColrDim, ColrBG
  TEXT 169, 173, "HAND", "CM", 1, 1, ColrMid, ColrBG
  IF pVis >= 2 THEN
    IF cachedBoardCnt <> boardCnt THEN
      EvalHand pCard(0), pCard(1), boardCnt, tsc, cachedHand$
      cachedBoardCnt = boardCnt
    ENDIF
    TEXT 169, 185, cachedHand$, "CM", 1, 1, ColrBright, ColrBG
  ELSE
    TEXT 169, 185, "...", "CM", 1, 1, ColrDim, ColrBG
  ENDIF

  RBOX 6, 222, 308, 56, 4, ColrDim, ColrBG
  FOR ti = 0 TO 3
    TEXT 12, 229 + ti * 12, logLine$(ti), "LT", 1, 1, ColrMid, ColrBG
  NEXT ti

  DrawStatusBar statusMsg$
END SUB

SUB DealAnim(targetX, targetY, statusMsg$, pVis, aiVis)
  LOCAL animI, cx, cy
  PlaySfx 0
  FOR animI = 1 TO 3
    cx = 16 + ((targetX - 16) * animI) \ 3
    cy = 103 + ((targetY - 103) * animI) \ 3
    DrawTable 0, statusMsg$, pVis, aiVis
    DrawCard cx, cy, 0, 0
    FRAMEBUFFER COPY F, N
    PAUSE 6
  NEXT animI
END SUB

SUB FlipCardAnim(tx, ty, cVal, statusMsg$)
  LOCAL wStep, wCur, xCur
  PlaySfx 0
  FOR wStep = 2 TO 1 STEP -1
    wCur = wStep * 12
    xCur = tx + (36 - wCur) \ 2
    DrawTable 0, statusMsg$, 2, 2
    RBOX xCur, ty, wCur, 48, 3, ColrBright, ColrPanel
    FRAMEBUFFER COPY F, N
    PAUSE 5
  NEXT wStep
  FOR wStep = 1 TO 3
    wCur = wStep * 12
    xCur = tx + (36 - wCur) \ 2
    DrawTable 0, statusMsg$, 2, 2
    IF wStep < 3 THEN
      RBOX xCur, ty, wCur, 48, 3, ColrBright, ColrPanel
    ELSE
      DrawCard tx, ty, cVal, 1
    ENDIF
    FRAMEBUFFER COPY F, N
    PAUSE 5
  NEXT wStep
END SUB
SUB PlayerTurn(finFlag)
  LOCAL callVal, canBet, keyCh$ LENGTH 8, keyCode, betVal, addVal, betMode, maxBetTo
  LOCAL facedInt, poInt, btpInt, interceptFlag
  IF pStack = 0 THEN EXIT SUB
  callVal = aiBet - pBet
  IF callVal < 0 THEN callVal = 0
  IF callVal > pStack THEN callVal = pStack

  IF callVal > 0 THEN facedInt = NN_SCALE ELSE facedInt = 0
  IF pot + callVal > 0 THEN poInt = (callVal * NN_SCALE) \ (pot + callVal) ELSE poInt = 0

  canBet = 0
  IF pStack > callVal AND aiStack > 0 THEN canBet = 1

  maxBetTo = MIN(pBet + pStack, aiBet + aiStack)
  betVal = minRaiseTo
  IF betVal > maxBetTo THEN betVal = maxBetTo
  betMode = 0

  IF callVal = 0 THEN
    IF canBet = 1 THEN DrawTable 0, "[C] CHECK   [R] BET", 2, 2 ELSE DrawTable 0, "[C] CHECK", 2, 2
  ELSE
    IF canBet = 1 THEN
      DrawTable 0, "[F] FOLD  [C] CALL $" + STR$(callVal) + "  [R] RAISE", 2, 2
    ELSE
      DrawTable 0, "[F] FOLD  [C] CALL $" + STR$(callVal), 2, 2
    ENDIF
  ENDIF
  FRAMEBUFFER COPY F, N

  DO
    DO : keyCh$ = INKEY$ : PAUSE 15 : LOOP WHILE keyCh$ = ""
    keyCode = ASC(keyCh$)

    IF betMode = 0 THEN
      IF keyCode = 27 THEN
        ExitGame
      ELSEIF (keyCh$ = "f" OR keyCh$ = "F") AND callVal > 0 THEN
        PlaySfx 3
        AddLog "PLAYER folds."
        styleShock = (oppState(1) * 3) \ 10
        sdMem = 64 + ((sdMem - 64) * 3) \ 4
        UpdateProfiler NN_SCALE, 0, facedInt, poInt
        UpdateMemory 0, 0, wetDelta
        UpdateBrain
        aiStack = aiStack + pot
        pot = 0
        finFlag = 2
        EXIT SUB
      ELSEIF keyCh$ = "c" OR keyCh$ = "C" OR keyCh$ = " " OR keyCode = 13 THEN
        IF callVal = 0 THEN
          PlaySfx 2
          AddLog "PLAYER checks."
          styleShock = MAX(0, oppState(1) - 83)
          handAggr = MAX(0, handAggr - 12)
          UpdateProfiler 0, 0, 0, 0
          UpdateMemory 0, 0, wetDelta
          UpdateBrain
        ELSE
          btpInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
          styleShock = MAX(0, oppState(1) - 83)
          handAggr = MAX(0, handAggr - 8)
          UpdateProfiler 42, btpInt, facedInt, poInt
          UpdateMemory 64, 0, wetDelta
          UpdateBrain
          PlaySfx 1
          pStack = pStack - callVal
          pBet = pBet + callVal
          pot = pot + callVal
          AddLog "PLAYER calls $" + STR$(callVal) + "."
        ENDIF
        EXIT SUB
      ELSEIF (keyCh$ = "r" OR keyCh$ = "R") AND canBet = 1 THEN
        PlaySfx 2
        betMode = 1
        DrawStatusBar "TO $" + STR$(betVal) + " [W/S]+- [ENTER] [ESC]"
        FRAMEBUFFER COPY F, N
      ENDIF
    ELSE
      IF keyCode = 27 OR keyCh$ = "f" OR keyCh$ = "F" THEN
        PlaySfx 2
        betMode = 0
        IF callVal = 0 THEN
          DrawStatusBar "[C] CHECK   [R] BET"
        ELSE
          DrawStatusBar "[F] FOLD  [C] CALL $" + STR$(callVal) + "  [R] RAISE"
        ENDIF
        FRAMEBUFFER COPY F, N
      ELSEIF keyCh$ = "s" OR keyCh$ = "S" OR keyCode = 129 THEN
        betVal = betVal - raiseStep
        IF betVal < MIN(minRaiseTo, maxBetTo) THEN betVal = MIN(minRaiseTo, maxBetTo)
        PlaySfx 2
        DrawStatusBar "TO $" + STR$(betVal) + " [W/S]+- [ENTER] [ESC]"
        FRAMEBUFFER COPY F, N
      ELSEIF keyCh$ = "w" OR keyCh$ = "W" OR keyCode = 128 THEN
        betVal = betVal + raiseStep
        IF betVal > maxBetTo THEN betVal = maxBetTo
        PlaySfx 2
        DrawStatusBar "TO $" + STR$(betVal) + " [W/S]+- [ENTER] [ESC]"
        FRAMEBUFFER COPY F, N
      ELSEIF keyCode = 13 OR keyCh$ = " " THEN
        addVal = betVal - pBet
        IF addVal > pStack THEN addVal = pStack
        btpInt = MIN(NN_SCALE, (addVal * NN_SCALE) \ MAX(1, pot + addVal))
        handAggr = MIN(NN_SCALE, handAggr + 48)
        pAggrMoves = pAggrMoves + 1
        styleShock = MIN(NN_SCALE, MAX(0, ((oppState(0) - 58) * 14) \ 10 + ((64 - oppState(1)) * 6) \ 10))
        IF memState(1) > 80 OR memState(2) < 60 OR btpInt > 75 THEN
          interceptFlag = NN_SCALE
          memShock = MAX(memShock, MIN(NN_SCALE, 70 + (btpInt \ 2)))
        ELSE
          interceptFlag = 0
        ENDIF
        UpdateProfiler 84, btpInt, facedInt, poInt
        UpdateMemory 64, interceptFlag, wetDelta
        UpdateBrain
        pStack = pStack - addVal
        pBet = pBet + addVal
        pot = pot + addVal
        raiseStep = MAX(raiseStep, pBet - aiBet)
        minRaiseTo = pBet + raiseStep
        streetRaises = streetRaises + 1
        IF street = 0 THEN pfAggressor = 0
        PlaySfx 1
        AddLog "PLAYER raises to $" + STR$(pBet) + "."
        EXIT SUB
      ENDIF
    ENDIF
  LOOP
END SUB

SUB AITurn(finFlag)
  LOCAL callVal, maxAiAdd
  IF aiStack = 0 THEN EXIT SUB
  DrawStatusBar "AI_BOT THINKING..."
  FRAMEBUFFER COPY F, N

  callVal = pBet - aiBet
  IF callVal < 0 THEN callVal = 0
  IF callVal > aiStack THEN callVal = aiStack

  aiActOut = 0 : aiRaiseAmt = 0
  DecideAIAction

  IF street = 0 THEN PAUSE 160

  maxAiAdd = MIN(aiStack, (pBet + pStack) - aiBet)

  IF aiActOut = 0 AND callVal > 0 THEN
    PlaySfx 3
    AddLog "AI_BOT folds."
    pStack = pStack + pot
    pot = 0
    finFlag = 2
  ELSEIF aiActOut = 2 AND aiRaiseAmt > callVal AND maxAiAdd > callVal THEN
    IF aiRaiseAmt > maxAiAdd THEN aiRaiseAmt = maxAiAdd
    aiStack = aiStack - aiRaiseAmt
    aiBet = aiBet + aiRaiseAmt
    pot = pot + aiRaiseAmt
    raiseStep = MAX(raiseStep, aiBet - pBet)
    minRaiseTo = aiBet + raiseStep
    streetRaises = streetRaises + 1
    aiBarrels = aiBarrels + 1
    UpdateMemory NN_SCALE, 0, 0
    IF street = 0 THEN pfAggressor = 1
    PlaySfx 1
    AddLog "AI_BOT raises to $" + STR$(aiBet) + "."
  ELSE
    IF callVal = 0 THEN
      PlaySfx 2
      AddLog "AI_BOT checks."
    ELSE
      PlaySfx 1
      aiStack = aiStack - callVal
      aiBet = aiBet + callVal
      pot = pot + callVal
      AddLog "AI_BOT calls $" + STR$(callVal) + "."
    ENDIF
  ENDIF
END SUB

SUB RunBettingRound(stFlag)
  LOCAL movesCnt, diffBet
  IF pStack = 0 AND aiStack = 0 THEN EXIT SUB
  IF pStack = 0 AND aiBet >= pBet THEN EXIT SUB
  IF aiStack = 0 AND pBet >= aiBet THEN EXIT SUB

  movesCnt = 0

  DO
    IF curTurn = 0 THEN
      PlayerTurn stFlag
      IF stFlag = 2 THEN EXIT SUB
      curTurn = 1
    ELSE
      AITurn stFlag
      IF stFlag = 2 THEN EXIT SUB
      curTurn = 0
    ENDIF

    movesCnt = movesCnt + 1

    IF pBet = aiBet AND movesCnt >= 2 THEN EXIT DO
    IF pStack = 0 AND aiBet >= pBet THEN EXIT DO
    IF aiStack = 0 AND pBet >= aiBet THEN EXIT DO
  LOOP

  IF pBet > aiBet THEN
    diffBet = pBet - aiBet
    pStack = pStack + diffBet
    pot = pot - diffBet
    pBet = aiBet
  ELSEIF aiBet > pBet THEN
    diffBet = aiBet - pBet
    aiStack = aiStack + diffBet
    pot = pot - diffBet
    aiBet = pBet
  ENDIF
END SUB
SUB WaitHandEnd
  LOCAL codeKey, keyPress$ LENGTH 8
  DO
    keyPress$ = INKEY$
    IF keyPress$ <> "" THEN
      codeKey = ASC(keyPress$)
      IF codeKey = 27 THEN ExitGame
      IF keyPress$ = " " OR codeKey = 13 THEN EXIT DO
    ENDIF
    PAUSE 15
  LOOP
  dealer = 1 - dealer
END SUB

SUB UpdateBlindLevel
  LOCAL newLvl
  newLvl = ((handNum - 1) \ HANDS_PER_LVL) + 1
  IF newLvl > 7 THEN newLvl = 7
  IF newLvl <> blindLvl THEN
    blindLvl = newLvl
    SELECT CASE blindLvl
      CASE 1 : sbCur = 10  : bbCur = 20
      CASE 2 : sbCur = 15  : bbCur = 30
      CASE 3 : sbCur = 25  : bbCur = 50
      CASE 4 : sbCur = 40  : bbCur = 80
      CASE 5 : sbCur = 60  : bbCur = 120
      CASE 6 : sbCur = 100 : bbCur = 200
      CASE 7 : sbCur = 150 : bbCur = 300
    END SELECT
    IF handNum > 1 THEN
      PlaySfx 1
      AddLog "*** BLINDS UP: $" + STR$(sbCur) + "/$" + STR$(bbCur) + " (LVL " + STR$(blindLvl) + ") ***"
    ENDIF
  ENDIF
END SUB

SUB PlayHand
  LOCAL stFlag, bi, newC, startAiStack, sdStrInt, sdAggrInt, sdPfInt, aiStrInt, sdBotSig
  LOCAL nameP$ LENGTH 20, nameAi$ LENGTH 20, scoreP AS FLOAT, scoreAi AS FLOAT
  LOCAL handDelta AS FLOAT

  startAiStack = aiStack
  handNum = handNum + 1
  UpdateBlindLevel
  ShuffleDeck
  boardCnt = 0
  cachedBoardCnt = -1
  pBet = 0 : aiBet = 0 : pot = 0
  street = 0
  raiseStep = bbCur
  minRaiseTo = bbCur * 2
  pfAggressor = -1
  streetRaises = 0
  handAggr = 0
  styleShock = 0
  memShock = 0
  pAggrMoves = 0
  aiBarrels = 0
  prevWetInt = 15
  wetInt = 15
  wetDelta = 0
  needBrainTick = 1

  memState(0) = 13
  memState(1) = 64
  memState(2) = 109
  memState(3) = 64 + ((memState(3) - 64) * 72) \ 100

  IF dealer = 0 THEN
    pBet = MIN(sbCur, pStack) : pStack = pStack - pBet
    aiBet = MIN(bbCur, aiStack) : aiStack = aiStack - aiBet
    AddLog "Hand #" + STR$(handNum) + ": PLAYER SB $" + STR$(pBet) + ", AI BB $" + STR$(aiBet)
    curTurn = 0
  ELSE
    aiBet = MIN(sbCur, aiStack) : aiStack = aiStack - aiBet
    pBet = MIN(bbCur, pStack)   : pStack = pStack - pBet
    AddLog "Hand #" + STR$(handNum) + ": AI SB $" + STR$(aiBet) + ", PLAYER BB $" + STR$(pBet)
    curTurn = 1
  ENDIF
  pot = pBet + aiBet
  PlaySfx 1

  DrawTable 0, "DEALING CARDS...", 0, 0
  FRAMEBUFFER COPY F, N

  pCard(0) = TakeCard()
  DealAnim 228, 166, "DEALING CARDS...", 0, 0
  aiCard(0) = TakeCard()
  DealAnim 228, 26, "DEALING CARDS...", 1, 0
  pCard(1) = TakeCard()
  DealAnim 270, 166, "DEALING CARDS...", 1, 1
  aiCard(1) = TakeCard()
  DealAnim 270, 26, "DEALING CARDS...", 2, 1

  DrawTable 0, "PREFLOP", 2, 2
  FRAMEBUFFER COPY F, N

  stFlag = 0
  RunBettingRound stFlag

  IF stFlag <> 2 THEN
    street = 1
    pBet = 0 : aiBet = 0 : raiseStep = bbCur : minRaiseTo = bbCur : streetRaises = 0
    curTurn = 1 - dealer
    AddLog "--- FLOP ---"
    FOR bi = 0 TO 2
      DealAnim 64 + bi * 41, 103, "DEALING FLOP...", 2, 2
      newC = TakeCard()
      FlipCardAnim 64 + bi * 41, 103, newC, "DEALING FLOP..."
      board(bi) = newC
      boardCnt = bi + 1
    NEXT bi
    CalcBoardWetness
    needBrainTick = 1
    RunBettingRound stFlag
  ENDIF

  IF stFlag <> 2 THEN
    street = 2
    pBet = 0 : aiBet = 0 : raiseStep = bbCur : minRaiseTo = bbCur : streetRaises = 0
    curTurn = 1 - dealer
    AddLog "--- TURN ---"
    DealAnim 64 + 3 * 41, 103, "DEALING TURN...", 2, 2
    newC = TakeCard()
    FlipCardAnim 64 + 3 * 41, 103, newC, "DEALING TURN..."
    board(3) = newC
    boardCnt = 4
    CalcBoardWetness
    needBrainTick = 1
    RunBettingRound stFlag
  ENDIF

  IF stFlag <> 2 THEN
    street = 3
    pBet = 0 : aiBet = 0 : raiseStep = bbCur : minRaiseTo = bbCur : streetRaises = 0
    curTurn = 1 - dealer
    AddLog "--- RIVER ---"
    DealAnim 64 + 4 * 41, 103, "DEALING RIVER...", 2, 2
    newC = TakeCard()
    FlipCardAnim 64 + 4 * 41, 103, newC, "DEALING RIVER..."
    board(4) = newC
    boardCnt = 5
    CalcBoardWetness
    needBrainTick = 1
    RunBettingRound stFlag
  ENDIF

  IF stFlag = 2 THEN
    DrawTable 0, "HAND COMPLETE. [SPACE] FOR NEXT", 2, 2
    FRAMEBUFFER COPY F, N
    handDelta = (aiStack - startAiStack) / (bbCur * 10.0)
    momentum = MIN(1.0, MAX(-1.0, momentum * 0.65 + handDelta * 0.35))
    WaitHandEnd
    EXIT SUB
  ENDIF

  EvalHand pCard(0), pCard(1), 5, scoreP, nameP$
  EvalHand aiCard(0), aiCard(1), 5, scoreAi, nameAi$

  sdStrInt = MIN(NN_SCALE, INT(scoreP / 55000.0))
  aiStrInt = MIN(NN_SCALE, INT(scoreAi / 55000.0))
  sdAggrInt = MIN(NN_SCALE, (pAggrMoves * NN_SCALE) \ 3)
  sdPfInt = (pfScore52(pCard(0), pCard(1)) * NN_SCALE) \ 100
  IF pAggrMoves >= 2 AND sdStrInt < 35 THEN
    sdMem = 115
  ELSEIF pAggrMoves = 0 AND sdStrInt > 65 THEN
    sdMem = 13
  ELSE
    sdMem = 64
  ENDIF
  UpdateProfiler 64, sdStrInt, sdAggrInt, sdPfInt

  IF aiBarrels >= 2 AND aiStrInt < 35 AND scoreP > scoreAi THEN
    sdBotSig = NN_SCALE
    UpdateMemory NN_SCALE, sdBotSig, 0
  ELSEIF aiBarrels >= 2 AND aiStrInt > 65 THEN
    sdBotSig = 0
    UpdateMemory NN_SCALE, sdBotSig, 0
  ELSE
    UpdateMemory 0, 64, 0
  ENDIF
  UpdateBrain

  IF scoreP > scoreAi THEN
    pStack = pStack + pot
    PlaySfx 4
    AddLog "SHOWDOWN: PLAYER wins $" + STR$(pot) + " (" + nameP$ + ")"
    DrawTable 1, "WIN $" + STR$(pot) + " (" + nameP$ + ") [SPACE]", 2, 2
  ELSEIF scoreAi > scoreP THEN
    aiStack = aiStack + pot
    PlaySfx 5
    AddLog "SHOWDOWN: AI wins $" + STR$(pot) + " (" + nameAi$ + ")"
    DrawTable 1, "AI WINS $" + STR$(pot) + " (" + nameAi$ + ") [SPACE]", 2, 2
  ELSE
    pStack = pStack + pot \ 2
    aiStack = aiStack + (pot - pot \ 2)
    PlaySfx 2
    AddLog "SHOWDOWN: SPLIT POT (" + nameP$ + ")"
    DrawTable 1, "SPLIT (" + nameP$ + ") [SPACE]", 2, 2
  ENDIF
  FRAMEBUFFER COPY F, N
  pot = 0
  handDelta = (aiStack - startAiStack) / (bbCur * 10.0)
  momentum = MIN(1.0, MAX(-1.0, momentum * 0.65 + handDelta * 0.35))
  WaitHandEnd
END SUB

DO
  pStack = START_STACK
  aiStack = START_STACK
  dealer = 0
  handNum = 0
  blindLvl = 0
  sbCur = 10
  bbCur = 20
  oppState(0) = 64
  oppState(1) = 64
  oppState(2) = 64
  memState(0) = 13
  memState(1) = 64
  memState(2) = 109
  memState(3) = 64
  brainState(0) = 109
  brainState(1) = 109
  brainState(2) = 64
  brainState(3) = 64
  brainState(4) = 64
  sdMem = 64
  momentum = 0.0
  logLine$(0) = "WELCOME TO PICOCALC HOLD'EM V2"
  logLine$(1) = "TOURNAMENT MODE (LVL UP: " + STR$(HANDS_PER_LVL) + " HANDS)"
  logLine$(2) = "START BLINDS: $" + STR$(sbCur) + "/$" + STR$(bbCur)
  logLine$(3) = ""

  DO WHILE pStack > 0 AND aiStack > 0
    PlayHand
  LOOP

  CLS ColrBG
  RBOX 24, 96, 272, 110, 6, ColrBright, ColrPanel
  IF pStack > 0 THEN
    PlaySfx 4
    TEXT 160, 125, ":: MATCH VICTORY ::", "CM", 1, 1, ColrBright, ColrPanel
    TEXT 160, 150, "AI_BOT BUSTED!", "CM", 1, 1, ColrMid, ColrPanel
  ELSE
    PlaySfx 5
    TEXT 160, 125, ":: BANKRUPT ::", "CM", 1, 1, ColrErrFg, ColrPanel
    TEXT 160, 150, "AI_BOT TOOK ALL CHIPS", "CM", 1, 1, ColrMid, ColrPanel
  ENDIF
  TEXT 160, 180, "[SPACE] NEW MATCH   [ESC] EXIT", "CM", 1, 1, ColrBright, ColrPanel
  FRAMEBUFFER COPY F, N

  DO
    endK$ = INKEY$
    IF endK$ <> "" THEN
      endAsc = ASC(endK$)
      IF endAsc = 27 THEN ExitGame
      IF endK$ = " " OR endAsc = 13 THEN EXIT DO
    ENDIF
    PAUSE 15
  LOOP
LOOP

PreflopData:
DATA 99, 92, 86, 80, 76, 66, 62, 58, 56, 52, 48, 45, 42
DATA 88, 96, 82, 75, 70, 60, 54, 50, 46, 42, 38, 35, 32
DATA 80, 76, 92, 72, 68, 58, 50, 44, 40, 36, 32, 29, 26
DATA 74, 68, 65, 88, 66, 58, 50, 42, 36, 32, 28, 25, 22
DATA 68, 62, 58, 56, 84, 58, 52, 45, 38, 30, 26, 23, 20
DATA 58, 50, 46, 46, 48, 78, 50, 44, 38, 30, 24, 20, 17
DATA 52, 42, 38, 36, 40, 38, 72, 46, 40, 34, 26, 20, 16
DATA 48, 38, 32, 30, 32, 32, 34, 66, 42, 36, 28, 22, 16
DATA 44, 34, 28, 24, 26, 24, 28, 30, 60, 38, 32, 24, 18
DATA 40, 30, 24, 20, 18, 18, 22, 24, 26, 55, 34, 26, 20
DATA 36, 26, 20, 16, 14, 12, 14, 16, 20, 22, 50, 28, 22
DATA 32, 22, 16, 14, 12, 10, 10, 12, 14, 16, 18, 46, 24
DATA 28, 18, 14, 12, 10,  8,  8,  8, 10, 12, 14, 16, 42

ProfilerNNData:
DATA -19, 77, -65, -48, 49, 36, -2, 31, -26, -34, 5, 47, -47, 28, 40, -23
DATA 16, -35, 10, -91, -46, -34, -13, -7, 22, 13, -40, -29, 62, -11, -3, 35
DATA -17, 19, 51, -91, 38, -36, -24, 5, -96, 25, 2, -45, 16, -36, 39, -40
DATA 18, 9, -2, -46, -2, 48, 30, -22, 11, -13, 9, 10, -15, -28, -5, 1
DATA -15, -6, -2, -64, -1, -18, 2, 14, -34, -21, 4, -29, 12, -67, -9, -45
DATA 19, 24, 16, -57, 23, -40, 59, 4, 6, 4, -5, 1, 42, -8, -80, 20
DATA 69, -54, 0, 25, 10, -35, -29, 1, 2, -18, -55, 33, -40, -7, 69, 59
DATA -56, -4, -42, 3, 38, 11, 51, 1, 31, -24, 9, -16, -6, -43, -38, 26
DATA 4778, 2652, 3659, 3574, 2805, 3802, 2743, 3957, 4926, 4608, 3392, 3079, 4020, 3429, 6388, 4064
DATA -13, 34, -16
DATA 37, 6, -10
DATA -32, 30, -44
DATA 17, 59, -6
DATA 21, -1, 39
DATA -18, 24, 25
DATA 8, -39, -11
DATA -12, -23, 26
DATA 41, -46, 55
DATA -32, 29, -9
DATA 53, -16, 49
DATA -21, 18, -55
DATA 49, 3, 54
DATA -15, -38, 5
DATA -30, 24, -13
DATA -3, 28, -18
DATA 5610, 5900, 6200

MemoryNNData:
DATA 5, -15, 41, -9, 8, 22, -15, 14, 81, 12, -27, -27, -50, 33, -36, -12
DATA -45, -6, 12, 11, -125, 52, -2, -1, 51, -32, 48, 4, 18, -26, 50, 28
DATA -21, 64, 73, 56, -7, -32, -73, -34, -14, -9, 30, -80, -6, 38, 30, 22
DATA 5, -30, 2, -28, 16, -27, 20, 10, 8, 26, 53, 0, -84, 12, 33, -18
DATA 20, 25, -68, 28, 16, 17, -135, 48, 41, -34, -75, 56, 42, -20, 18, 4
DATA -23, 22, -46, -26, -19, 58, 35, 35, 35, 29, -8, -22, 49, 26, -25, 43
DATA -12, 8, 5, -22, 0, -5, 1, 11, 12, 9, -8, 5, 7, -20, 23, 41
DATA 47, -3, -4, -3, 36, -18, 51, -50, -2, 33, -18, -35, -77, -17, -35, -23
DATA 40, 21, -12, 43, 3, 9, -27, 20, 17, 31, 18, -42, 28, -17, 22, -12
DATA -6, 40, -20, -7, -5, 2, 23, -11, 48, -17, 5, 47, -11, 30, 45, -19
DATA -39, -10, 30, -17, -7, -42, -2, -50, 18, 73, -4, 11, 0, 27, -97, 42
DATA 7452, 3643, 278, 3684, 4961, 3530, 3330, 4104, 5578, 2564, 1035, 6414, 5690, 2540, 7820, 3825
DATA -18, 11, 54, -45
DATA -13, -91, -64, -2
DATA -61, -33, 3, 36
DATA 0, -38, 32, 0
DATA -157, 42, 52, -9
DATA 52, 23, -33, -8
DATA 56, 50, -115, -44
DATA 61, -27, -17, -37
DATA 12, 24, 5, -21
DATA -11, 15, 23, 74
DATA -48, 33, 28, 47
DATA -56, -18, 134, 62
DATA 20, 18, -79, 14
DATA 35, 38, 24, 52
DATA -46, 25, 40, -31
DATA 39, 3, 31, 20
DATA 5299, 4454, 5422, 3376

BrainNNData:
DATA -1, 38, 41, -15, 33, 10, 7, -21, -3, 36, -52, -36, 10, 53, -40, -1, 20, -52, -108, -10, -25, 12, 12, -13
DATA 64, 47, 41, 3, 38, -6, -33, 10, 42, 19, 12, -15, 5, 70, -2, -29, -9, 7, -2, -3, 17, -18, -22, -11
DATA -2, -4, 27, -17, -6, 10, -12, -21, 12, 21, 2, -13, -5, -19, 15, 23, 7, -3, -63, 16, 23, 24, -4, -30
DATA -15, 29, -25, -37, -15, -11, 11, 6, 1, 1, -2, 20, -23, 26, 0, 19, 16, -30, -97, -5, -31, -21, 0, 33
DATA -5, 37, -10, -19, 7, 22, 7, -35, 5, -33, 112, -34, 10, 3, 6, 0, -12, 1, 100, -41, 21, 30, 17, -25
DATA 7, 42, -7, -11, 40, 15, -14, -2, -11, -15, -11, 7, 23, -4, -10, -55, 9, -33, 23, -10, 14, 6, 16, 22
DATA -20, 40, 41, -4, -7, -40, -1, -16, -23, -9, -12, -44, -15, 75, 37, 48, -35, 24, -69, -36, 18, -2, 2, 4
DATA -40, 17, 37, -11, -46, -3, -95, -7, 1, -18, -261, -45, -9, 49, -11, 40, -24, -54, 6, 103, 12, -54, -1, -17
DATA 17, 44, 1, -17, -12, 5, -6, -8, 24, 28, 4, -14, 116, 35, 49, -6, -68, -30, -50, 3, -59, 25, 69, 30
DATA 10, 10, 14, -1, 5, -39, -47, -17, 33, -69, 8, 48, 2, 24, -17, -16, -10, -23, 7, 19, 5, -24, 23, -21
DATA 29, 36, -45, -31, 32, -8, -2, -38, 0, -2, 1, 2, 35, 43, -30, -1, 5, -23, 5, 7, 16, -7, 9, 26
DATA -8, 24, 10, 11, 28, 0, 0, 27, 43, 7, 16, 2, 20, 27, -3, 14, 13, -52, -61, -1, 11, 16, -14, -23
DATA -6, -18, 15, -4, -11, 37, -2, -37, -19, 0, -7, 34, -11, -19, -5, 14, 5, -13, 36, 0, -7, 16, 12, -14
DATA -29, 32, -16, -4, 20, -6, 8, 0, 16, 24, 5, 15, -22, 55, 21, -8, 9, 25, 15, 12, 0, 2, 43, 2
DATA -15, 22, -14, -3, -17, 64, 17, -20, -10, 15, 0, -13, 1, 1, 0, -11, 2, 16, 6, 25, -10, -7, -8, 26
DATA 51, 24, -8, -27, -19, -55, 33, 7, -63, -41, 4, -30, 15, -7, -5, 21, -23, -36, -23, 8, -8, 4, -30, 25
DATA -21, -5, 22, -40, -8, 6, 41, -26, 23, 45, 15, -10, -11, 21, 25, 18, 15, -47, 0, 7, 9, 3, 19, -28
DATA 6299, 6131, 3111, 3458, 3715, 3924, 8334, 3008, 4355, 4960, 2420, 3839, 2697, 6610, 4264, 2099, 4937, 3659, 3321, 2926, 5516, 4621, 995, 4039
DATA 42, -11, 35, -5, -18
DATA 46, 8, 16, 22, -1
DATA -27, 10, -42, 5, 5
DATA 2, -20, -5, -8, 16
DATA -13, 19, -4, 9, 33
DATA 5, 2, 67, -21, 18
DATA 54, 26, -2, 23, -18
DATA 15, -1, -3, -46, -9
DATA 15, -17, 10, -20, -11
DATA 12, -18, 18, 34, -13
DATA -25, 3, 3, -21, 16
DATA -1, 0, 5, -11, -22
DATA -17, -40, -2, -12, 11
DATA -18, 34, -33, 11, 26
DATA 32, -25, -29, -16, 18
DATA -11, -5, -3, -13, 34
DATA 2, 33, 23, 24, -41
DATA 12, 7, 30, 16, -8
DATA 1, 1, 1, -71, 138
DATA -35, 5, 41, 3, -37
DATA 15, 49, -19, 2, -1
DATA 44, -25, -1, 10, -23
DATA -20, -24, 5, -27, 10
DATA 7, -4, 4, 4, 7
DATA 5046, 6913, 5989, 4544, 5355

PreflopNNData:
DATA -10, 335, -23, -176, -100, 140, -52, -374, -58, -208, -64, -92, -103, 91, -174, -164, 244, -173, -40, 66, 225, -34, -101, -159
DATA 1, -4, -8, 2, 12, -17, -7, 2, 5, -2, -2, 1, -7, -8, -6, 1, -6, -5, -6, 7, 11, 0, -7, -3
DATA -58, 170, 29, 279, 137, 81, 133, 6, 265, 229, 340, 147, 117, 113, -174, 178, 123, 131, -84, 110, 12, 27, 151, 200
DATA -29, 11, 456, -165, -14, 85, 42, -30, -39, -120, -30, -40, 137, 108, 342, -57, 23, 152, 517, -28, 251, 537, 15, 0
DATA 16, 90, 97, 53, -2, 287, -9, -36, 13, -22, 29, 6, 194, -15, 222, 124, 21, 111, 176, 7, 214, 109, 8, -7
DATA 3, -1, 0, 1, 1, 1, -1, 0, 0, 0, 0, -1, -1, 2, 0, -1, 0, 1, 0, 2, 0, 1, 0, -3
DATA -7, 10, -3, -22, -4, -2, 0, -3, 3, -14, -1, 13, 5, -2, 8, -1, 2, 2, 4, 5, -2, -2, 2, 2
DATA -37, -37, 1, -2, 0, -6, -12, 47, -8, 11, -10, -8, -1, -14, 9, 9, -30, -12, 4, -31, -25, -6, 16, 10
DATA -18, 3, 1, -14, 0, -5, 0, -3, -1, -5, -3, 3, -1, 1, -3, -3, 0, -1, 1, -2, 0, -2, 0, 7
DATA 6, -29, -2, -24, -19, -5, -22, 29, -21, 2, -30, -19, -6, -23, -7, -12, -32, -35, 6, -53, -7, -8, -1, -9
DATA 16, -38, -3, -26, 4, 7, -7, 65, 3, 7, -11, -6, 11, -15, 3, 1, -48, -5, 4, -25, -24, -6, 21, 23
DATA -37, 1, 0, -1, 4, 0, -1, 0, -7, 1, -1, 0, -2, 1, 0, 4, 2, -3, 0, -5, -5, -1, 5, 2
DATA -17, 0, -1, 0, 4, 3, -3, -1, -7, 1, -2, -1, -1, 2, 1, 2, 1, -2, 0, -4, -3, 0, 6, 2
DATA -70, -28, 1, 8, 19, 0, 1, 43, 4, 15, 6, 3, 7, -9, 13, 17, -22, 14, 1, -11, -25, 1, 17, 17
DATA -20, 1, 0, -2, 3, 2, -3, -1, -6, -1, -1, -4, -5, -1, 0, 2, 2, -6, 1, -12, -4, -1, 4, 3
DATA 3090, -43939, -26321, -18356, -1338, -2690, 1595, 22348, -24503, -3012, -33234, 1106, -23899, -1737, 490, -8162, -18291, 2766, -27771, 7353, -37587, -33316, -5703, -9784
DATA 22, 13, -13, -6
DATA 0, 112, 550, 958
DATA 0, -764, 27, 213
DATA 0, 108, 261, -237
DATA -4, 128, -29, -197
DATA -1, 95, 268, 67
DATA -8, -117, -115, -262
DATA 0, -98, -71, -426
DATA -5, 37, 43, -289
DATA 1, 96, 319, -127
DATA 5, -101, -95, -346
DATA 4, 102, -246, -223
DATA -1, -183, -325, -255
DATA 1, -209, -41, -208
DATA 0, -131, -397, 170
DATA -1, -46, -279, -160
DATA 0, 39, 233, 937
DATA 1, -109, 152, -155
DATA -1, -505, -47, 236
DATA 2, 102, -186, -249
DATA -1, 465, 395, 698
DATA 2, -485, -254, 125
DATA 5, -83, -112, -186
DATA -1, -14, 119, -192
DATA -66, 12119, 16928, 33530

PostflopNNData:
DATA -48, 32, -4, -20, -77, -21, 13, -2, 65, -2, -58, 107, -67, -9, 47, -21, -67, 80, 34, 94, -50, -15, -136, 76, 49, 81, 17, -2, 47, -64, -46, 6
DATA 65, 4, 31, 7, -56, -21, 60, 135, 45, 32, -6, 20, -54, -14, 60, -27, -56, 44, 44, 11, -231, 70, -83, 9, 46, 39, -79, 24, -14, -64, 105, 4
DATA -7, 7, 17, -2, -14, -6, 3, 20, 11, 31, -1, 8, 17, -30, -19, -25, 13, -14, 7, -1, 5, 16, -6, -20, 22, 2, 40, 4, 5, -33, -1, 1
DATA 29, 17, -178, -100, 54, 10, -57, 181, -22, -5, 34, -152, 29, 2, -51, -46, 16, -21, 103, -8, -12, -118, -6, -8, -56, 19, 149, -70, -144, 14, -11, -33
DATA -23, 16, 5, 16, 18, -1, 17, 5, 7, 23, -1, 6, 0, -42, 7, -8, -44, 4, 38, 14, 21, -18, 7, -40, -6, -11, -11, -2, -2, 2, 0, 2
DATA 9, 35, 6, 3, 12, 3, 1, -3, -2, -27, -1, -4, -8, -6, -17, -35, 3, 9, -3, -13, -20, 8, 3, 12, 6, 15, 22, 11, 9, 11, -150, 0
DATA -8, -40, -5, -2, 4, 0, 4, -6, -1, -24, 1, 1, 2, 0, -1, -35, 4, -4, 3, 9, -7, 0, -1, -6, 0, 2, 5, 5, 7, -2, 27, 0
DATA 16, 17, -297, 32, 31, -11, -22, 74, 23, -27, -3, 7, 15, -26, -32, 6, -2, 39, 11, 25, -1, -1, -14, 15, 29, -23, -47, -16, -6, 12, -1, 14
DATA -1, 8, -13, -1, -2, 0, -2, -15, -1, 3, 1, 0, -9, -4, -8, 6, 1, -4, 3, 9, 0, -4, 8, 3, -13, -7, -7, 9, -2, -4, 0, 0
DATA -4, 21, -18, -1, 3, 0, -4, -11, 1, -32, 0, -1, -3, -39, 5, 8, 0, 2, -16, -2, -1, 7, 20, 2, -8, 12, 8, -4, 5, 1, 1, -1
DATA 22, 36, -1, 32, 14, -1, -12, 3, 6, -13, -2, -5, -19, 14, 1, 2, 14, 1, -7, 15, 5, 20, 21, 2, -15, 9, 1, -17, -13, 11, 1, 0
DATA 1, 43, 11, 8, 3, -2, 7, 11, 3, -14, 12, -11, 27, -13, 7, -19, 28, 2, 10, -1, -5, 24, -1, 21, 13, 37, -5, -19, 19, 8, 0, 0
DATA 44, 62, -41, -26, 4, -93, -3, -20, -93, -22, 1, 5, -18, -10, -3, 5, -6, 8, 0, -4, 15, 30, 43, 9, -16, -6, -10, 25, 26, -16, 3, 3
DATA -19, 58, 2, 24, 10, -1, 29, 2, 4, -30, -1, 5, 20, 1, 19, -10, 11, 17, 5, 3, -9, -11, 1, -6, -24, 2, 21, 2, -2, -19, -4, 1
DATA -30, 18, -2, 0, 1, 1, -17, -15, -1, 29, 0, -5, 29, -28, -20, -26, -8, 13, 32, -7, 10, 2, -2, 14, -7, 6, -16, 10, 19, -10, -7, -1
DATA 7, 2, 1, -18, 0, 0, -8, 5, 3, -21, -4, 5, 7, -20, 19, -33, -13, 4, 6, -6, -6, -6, 2, -3, 1, -21, -14, -4, 15, 14, 0, 0
DATA -7, 45, 57, -16, -10, -4, 37, 22, 16, -6, -3, -16, 2, 4, 22, 3, 18, 21, 10, 6, -14, -40, -39, 4, 70, -23, 11, -46, -5, 45, -8, -162
DATA 18, -19, 1, -37, -5, 91, 25, 7, -81, -44, -123, 19, 6, 10, 3, 1, -21, -22, 5, -8, 12, 24, 8, -2, -15, -11, 17, 42, 28, -9, 0, 5
DATA -1, -4, 3, 17, 13, -1, 6, -2, 3, -12, 2, -9, -5, 13, -10, 9, 20, 11, -5, 14, -6, 15, 0, 11, -1, 13, 9, 6, -2, 0, 0, 0
DATA 1, 25, 1, 10, -3, -1, 11, -4, 2, -22, 0, -5, 9, -12, 15, 69, 15, -11, -6, 20, 0, -4, 2, 6, -8, 8, -2, -10, 2, 4, 1, 0
DATA 31, 32, 0, -7, -11, 2, -36, -3, 0, -48, 0, -8, -1, 3, 19, -17, 7, -26, -23, -1, -7, -6, 7, 12, 3, -11, -5, -10, 6, 33, 2, -1
DATA -17, 19, 6, -6, -13, 0, 10, -4, 3, -19, -1, -1, -9, -36, 15, 4, 20, -12, -10, -17, -1, 2, -2, 15, -4, 12, 11, -11, -15, 3, 1, 0
DATA 5695, 6746, 5611, 10596, 9166, 1044, 3893, -6613, 5583, 2854, 8515, 8049, 7453, 2119, 2602, 2898, 8822, 916, -386, -801, 9404, 6253, 4915, 278, 5128, 1314, -1782, 10962, 3058, 8423, 9177, 10511
DATA 9, 8, 15, 48, 44, 1, 8, -15, -2, 23, -29, 23, 8, 5, -7, 2
DATA -15, 18, 1, -30, 55, 30, 2, -19, -39, -58, -25, -54, -66, -24, -43, 1
DATA -31, -57, 14, -38, -74, -27, 0, -11, -5, -6, 18, -11, -17, 62, 18, 5
DATA 4, -77, 1, -98, 46, -38, 8, 12, 23, -39, 3, -9, -3, -18, -53, 24
DATA 7, 51, -75, 71, 79, 0, -43, -49, 51, -14, 48, -20, -8, 35, 39, 75
DATA 57, 16, 14, -5, -53, 10, -21, -2, 20, -21, 20, -41, 17, 52, -1, -43
DATA 18, 2, -20, -26, -1, -15, 18, -16, -26, 21, -8, -18, -44, -16, -34, 1
DATA 44, 38, -2, 31, -69, 15, -28, 19, 0, 16, -48, -8, 18, 17, 57, 14
DATA -12, 6, -24, 10, 34, -1, 27, 12, -16, 29, -2, 18, -40, -9, -11, 33
DATA 8, -3, -16, -13, -18, -40, 15, 28, -33, 22, 39, 3, 4, 15, 28, -15
DATA -9, 109, 31, 24, 23, -50, 9, 8, -5, -10, -38, -13, 18, -2, 9, 0
DATA -29, -16, 2, -29, 37, -20, -10, 15, 43, 46, -7, 8, 18, -39, -64, -47
DATA -12, -5, -41, 52, 58, -3, -21, -26, 36, -23, 21, -6, -7, 39, 2, 18
DATA -6, -14, -18, -17, -6, -1, -22, -20, -1, 3, 5, -2, 24, -10, -17, 40
DATA -7, -39, 0, -21, 23, 28, 31, 30, -10, 14, 1, -46, -52, -10, 5, -42
DATA -13, 12, -18, -9, 5, -8, 2, -18, -1, 23, 10, 24, -40, 14, 5, -16
DATA 21, 20, 29, 14, 37, -68, 17, -21, 64, -24, 30, -33, -24, 40, 11, 24
DATA -6, 9, -21, -12, -55, 16, 10, 26, -24, 34, -29, -26, -17, -7, -11, -104
DATA 12, 18, -69, 45, -40, 16, 16, 4, 4, 14, -31, -22, -3, 14, 28, -41
DATA -10, 43, -34, 17, -71, 58, -8, 20, -38, 18, -26, 4, -21, -8, 18, -73
DATA -6, 21, 0, 5, 61, -34, 24, 3, 31, 24, 17, 11, 3, 21, 13, 38
DATA -13, -63, 0, -30, 61, 0, 40, -14, -15, 5, -7, -18, -3, -10, -23, 35
DATA -138, -19, -31, 1, 30, 8, 51, 4, -2, 31, -2, 1, 27, -21, -19, -26
DATA 3, 35, -3, -4, -42, 57, -5, 20, -21, 36, -16, 36, 7, -22, -8, -49
DATA 26, -47, -25, -66, -18, 14, 15, 12, 4, -22, 26, -52, -32, 7, -42, -106
DATA -54, -19, 27, 22, -26, 20, -22, 43, -33, 38, -20, -14, -34, -40, 16, -35
DATA 15, 31, 12, 52, -45, 36, -16, -6, 8, 26, -27, -11, -15, 30, 36, -5
DATA -47, -7, 23, -18, 81, -31, 33, 46, 10, -2, 9, 13, -52, -12, 5, -5
DATA -24, -52, -26, -98, -13, -41, 13, 32, -17, 15, 28, -2, -34, -42, -29, 58
DATA 2, 12, -24, 20, 25, -44, -32, -8, 52, 3, -20, -5, 13, 35, 15, 41
DATA -123, -17, 31, -21, -36, 14, 20, 103, 1, 2, 56, 38, -29, 39, -5, -11
DATA 62, 14, -35, -11, -85, 15, -11, -11, 10, -14, -5, 38, -28, 34, 4, -73
DATA 2789, 4336, 2389, 2963, 8637, 1801, 3785, 4098, 4649, 3570, 3653, 3178, 3547, 4950, 3892, 2043
DATA 0, 4, 43, 6
DATA 0, -75, 25, 19
DATA -14, 24, 27, -42
DATA 0, -21, -67, -38
DATA 0, -1, -52, -70
DATA 0, 60, 55, 46
DATA 0, -69, 24, 55
DATA 0, 27, 90, 37
DATA 0, 13, -34, -46
DATA 0, 58, 26, 74
DATA 0, -28, 15, -26
DATA 29, 10, 14, 0
DATA 35, -14, 4, -24
DATA 0, 0, -29, -49
DATA 0, -13, -77, -138
DATA 0, -3, 54, 96
DATA 0, 4749, 3015, 3843