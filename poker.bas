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

DIM profIn(7), profH1(11), oppState(2)
DIM profW1(7, 11), profB1(11)
DIM profW2(11, 2), profB2(2)

DIM brainIn(11), brainH1(15), brainState(3)
DIM brainW1(11, 15), brainB1(15)
DIM brainW2(15, 3), brainB2(3)

DIM pfIn(12), pfH1(19), pfOut(3)
DIM pfW1(12, 19), pfB1(19)
DIM pfW2(19, 3), pfB2(3)

DIM postIn(16), postH1(23), postH2(11), postOut(3)
DIM postW1(16, 23), postB1(23)
DIM postW2(23, 11), postB2(11)
DIM postW3(11, 3), postB3(3)

DIM momentum AS FLOAT
DIM sdMem, handAggr, styleShock, pAggrMoves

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
  FOR wi = 0 TO 7 : FOR wj = 0 TO 11 : READ profW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 11 : READ profB1(wj) : NEXT wj
  FOR wi = 0 TO 11 : FOR wj = 0 TO 2 : READ profW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 2 : READ profB2(wj) : NEXT wj

  RESTORE BrainNNData
  FOR wi = 0 TO 11 : FOR wj = 0 TO 15 : READ brainW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 15 : READ brainB1(wj) : NEXT wj
  FOR wi = 0 TO 15 : FOR wj = 0 TO 3 : READ brainW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ brainB2(wj) : NEXT wj

  RESTORE PreflopNNData
  FOR wi = 0 TO 12 : FOR wj = 0 TO 19 : READ pfW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ pfB1(wj) : NEXT wj
  FOR wi = 0 TO 19 : FOR wj = 0 TO 3 : READ pfW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ pfB2(wj) : NEXT wj

  RESTORE PostflopNNData
  FOR wi = 0 TO 16 : FOR wj = 0 TO 23 : READ postW1(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 23 : READ postB1(wj) : NEXT wj
  FOR wi = 0 TO 23 : FOR wj = 0 TO 11 : READ postW2(wi, wj) : NEXT wj : NEXT wi
  FOR wj = 0 TO 11 : READ postB2(wj) : NEXT wj
  FOR wi = 0 TO 11 : FOR wj = 0 TO 3 : READ postW3(wi, wj) : NEXT wj : NEXT wi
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

  minPfScore = 14 + (brainState(2) * 60) \ NN_SCALE
  IF pfAggressor = 0 THEN minPfScore = minPfScore + 8
  IF minPfScore > 78 THEN minPfScore = 78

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

  FOR wj = 0 TO 11
    acc = profB1(wj)
    FOR wi = 0 TO 7
      acc = acc + profIn(wi) * profW1(wi, wj)
    NEXT wi
    acc = acc \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    profH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 2
    acc = profB2(wj)
    FOR wi = 0 TO 11
      acc = acc + profH1(wi) * profW2(wi, wj)
    NEXT wi
    acc = acc \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    oppState(wj) = acc
  NEXT wj
END SUB

SUB UpdateBrain
  LOCAL wi, wj, acc
  brainIn(0) = oppState(0)
  brainIn(1) = oppState(1)
  brainIn(2) = oppState(2)
  brainIn(3) = styleShock
  brainIn(4) = sdMem
  brainIn(5) = handAggr
  brainIn(6) = (street * NN_SCALE) \ 3
  IF dealer = 1 THEN brainIn(7) = NN_SCALE ELSE brainIn(7) = 0
  brainIn(8) = brainState(0)
  brainIn(9) = brainState(1)
  brainIn(10) = brainState(2)
  brainIn(11) = brainState(3)

  FOR wj = 0 TO 15
    acc = brainB1(wj)
    FOR wi = 0 TO 11
      acc = acc + brainIn(wi) * brainW1(wi, wj)
    NEXT wi
    acc = acc \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    acc = brainB2(wj)
    FOR wi = 0 TO 15
      acc = acc + brainH1(wi) * brainW2(wi, wj)
    NEXT wi
    acc = acc \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainState(wj) = acc
  NEXT wj
END SUB

SUB DecideAIAction(actOut, raiseAmt)
  LOCAL toCall, effStack, wi, wj, acc, targetBet, bestAct, canRaise
  LOCAL eqInt, poInt, sprInt, bbLeftInt, drawInt, wetInt, momInt, bestVal
  LOCAL dSuit(3), bSuit(3), bRank(14), rMsk, brMsk, cTmp, rBit, kRun
  MATH SET 0, dSuit()
  MATH SET 0, bSuit()
  MATH SET 0, bRank()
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

  UpdateBrain

  canRaise = 0
  IF effStack > toCall AND pStack > 0 THEN canRaise = 1

  IF street = 0 THEN
    eqInt = (pfScore52(aiCard(0), aiCard(1)) * NN_SCALE) \ 100
    pfIn(0) = eqInt
    IF dealer = 1 THEN pfIn(1) = NN_SCALE ELSE pfIn(1) = 0
    pfIn(2) = bbLeftInt
    pfIn(3) = poInt
    pfIn(4) = (MIN(streetRaises, 3) * NN_SCALE) \ 3
    pfIn(5) = momInt
    pfIn(6) = oppState(0)
    pfIn(7) = oppState(1)
    pfIn(8) = oppState(2)
    pfIn(9) = brainState(0)
    pfIn(10) = brainState(1)
    pfIn(11) = brainState(2)
    pfIn(12) = brainState(3)

    FOR wj = 0 TO 19
      acc = pfB1(wj)
      FOR wi = 0 TO 12
        acc = acc + pfIn(wi) * pfW1(wi, wj)
      NEXT wi
      acc = acc \ NN_SCALE
      IF acc < 0 THEN acc = 0
      IF acc > NN_SCALE THEN acc = NN_SCALE
      pfH1(wj) = acc
    NEXT wj

    FOR wj = 0 TO 3
      acc = pfB2(wj)
      FOR wi = 0 TO 19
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
      IF pfOut(2) > bestVal THEN bestAct = 2 : bestVal = pfOut(2)
      IF pfOut(3) > bestVal THEN bestAct = 3 : bestVal = pfOut(3)
    ENDIF

    IF bestAct = 0 THEN
      actOut = 0 : raiseAmt = 0 : EXIT SUB
    ELSEIF bestAct = 1 THEN
      actOut = 1 : raiseAmt = 0 : EXIT SUB
    ELSEIF bestAct = 2 THEN
      targetBet = MAX(INT(bbCur * 2.5), pBet + INT((pot + toCall) * 0.85))
    ELSE
      targetBet = aiBet + effStack
    ENDIF

    IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
    targetBet = (targetBet \ 10) * 10
    IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
    IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
    raiseAmt = targetBet - aiBet
    IF raiseAmt > toCall THEN actOut = 2 ELSE actOut = 1 : raiseAmt = 0
    EXIT SUB
  ENDIF

  eqInt = INT(CalcMonteCarloEquity() * NN_SCALE)

  drawInt = 0 : wetInt = 0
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

  postIn(0) = eqInt
  postIn(1) = drawInt
  postIn(2) = wetInt
  postIn(3) = poInt
  postIn(4) = sprInt
  postIn(5) = (street * NN_SCALE) \ 3
  IF pfAggressor = 1 THEN postIn(6) = NN_SCALE ELSE postIn(6) = 0
  postIn(7) = (MIN(streetRaises, 3) * NN_SCALE) \ 3
  postIn(8) = momInt
  postIn(9) = oppState(0)
  postIn(10) = oppState(1)
  postIn(11) = oppState(2)
  IF dealer = 1 THEN postIn(12) = NN_SCALE ELSE postIn(12) = 0
  postIn(13) = brainState(0)
  postIn(14) = brainState(1)
  postIn(15) = brainState(2)
  postIn(16) = brainState(3)

  FOR wj = 0 TO 23
    acc = postB1(wj)
    FOR wi = 0 TO 16
      acc = acc + postIn(wi) * postW1(wi, wj)
    NEXT wi
    acc = acc \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 11
    acc = postB2(wj)
    FOR wi = 0 TO 23
      acc = acc + postH1(wi) * postW2(wi, wj)
    NEXT wi
    acc = acc \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH2(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    acc = postB3(wj)
    FOR wi = 0 TO 11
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
    actOut = 0 : raiseAmt = 0 : EXIT SUB
  ELSEIF bestAct = 1 THEN
    actOut = 1 : raiseAmt = 0 : EXIT SUB
  ELSEIF bestAct = 2 THEN
    targetBet = pBet + INT((pot + toCall) * 0.50)
  ELSE
    targetBet = pBet + INT((pot + toCall) * 1.00)
  ENDIF

  IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
  targetBet = (targetBet \ 10) * 10
  IF targetBet < minRaiseTo THEN targetBet = minRaiseTo
  IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
  raiseAmt = targetBet - aiBet
  IF raiseAmt > toCall THEN actOut = 2 ELSE actOut = 1 : raiseAmt = 0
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
  LOCAL facedInt, poInt, btpInt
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
          UpdateBrain
        ELSE
          btpInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
          styleShock = MAX(0, oppState(1) - 83)
          handAggr = MAX(0, handAggr - 8)
          UpdateProfiler 42, btpInt, facedInt, poInt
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
        UpdateProfiler 84, btpInt, facedInt, poInt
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
  LOCAL botAct, botRaise, callVal, maxAiAdd
  IF aiStack = 0 THEN EXIT SUB
  DrawStatusBar "AI_BOT THINKING..."
  FRAMEBUFFER COPY F, N

  callVal = pBet - aiBet
  IF callVal < 0 THEN callVal = 0
  IF callVal > aiStack THEN callVal = aiStack

  DecideAIAction botAct, botRaise

  IF street = 0 THEN PAUSE 160

  maxAiAdd = MIN(aiStack, (pBet + pStack) - aiBet)

  IF botAct = 0 AND callVal > 0 THEN
    PlaySfx 3
    AddLog "AI_BOT folds."
    pStack = pStack + pot
    pot = 0
    finFlag = 2
  ELSEIF botAct = 2 AND botRaise > callVal AND maxAiAdd > callVal THEN
    IF botRaise > maxAiAdd THEN botRaise = maxAiAdd
    aiStack = aiStack - botRaise
    aiBet = aiBet + botRaise
    pot = pot + botRaise
    raiseStep = MAX(raiseStep, aiBet - pBet)
    minRaiseTo = aiBet + raiseStep
    streetRaises = streetRaises + 1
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
  LOCAL stFlag, bi, newC, startAiStack, sdStrInt, sdAggrInt, sdPfInt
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
  pAggrMoves = 0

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
  brainState(0) = 64
  brainState(1) = 64
  brainState(2) = 64
  brainState(3) = 64
  sdMem = 64
  momentum = 0.0
  logLine$(0) = "WELCOME TO PICOCALC HOLD'EM"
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
DATA 17, 3, -5, 5, 34, 38, 25, -37, -14, -12, 31, 10
DATA -37, -38, 48, -79, -12, 17, -7, 20, 8, -25, -12, -18
DATA 37, 70, 61, 30, -12, -34, 16, -32, -43, 10, 99, 24
DATA 0, -21, 6, -22, 2, 2, 24, -29, 23, -25, -29, -4
DATA 18, 21, 6, -7, 16, 7, -39, -33, -8, -10, 87, -16
DATA -16, -34, 47, 89, -12, 57, -101, 14, -15, -8, -10, -65
DATA -54, -44, 26, -9, 23, -9, 83, -37, -37, -1, 89, 23
DATA 35, 21, -5, 25, -48, 11, 34, -31, -23, -18, -52, -7
DATA 3436, 1362, -172, -252, 4122, 5167, 4365, 2468, 5532, 1207, 5245, 7248
DATA 0, -74, -14
DATA 70, -105, 34
DATA 37, 27, 31
DATA 29, 25, 33
DATA -13, 11, -5
DATA 39, -22, 29
DATA -4, 53, -26
DATA -32, -3, -17
DATA -22, -52, 27
DATA -34, -47, 5
DATA -43, 27, -6
DATA -51, -20, -25
DATA 7116, 3922, 5750

BrainNNData:
DATA -16, -55, -16, -30, -30, -36, 6, -89, 12, 29, 9, 16, 51, 1, -30, -5
DATA -63, 27, 32, 9, 9, 27, 38, 27, -8, -20, 7, -6, 32, -11, 14, 0
DATA -48, -1, 0, -31, -27, 6, 6, 10, 36, -31, 8, 38, 20, -34, -20, -10
DATA 11, -11, -34, -5, -12, 57, -3, 81, 15, -67, 75, -71, 36, -57, -33, -76
DATA -4, -7, -47, -4, 87, 48, 16, 23, -60, -24, 17, 9, 15, -6, 49, -22
DATA -49, -18, -19, 10, -18, -52, 0, 14, 8, 25, 14, -36, 21, 8, 27, -6
DATA -2, 16, -15, 9, -1, 34, 13, 36, 21, 35, 14, 11, -15, -2, 10, 7
DATA 31, -2, 2, 10, 25, -4, 36, 7, 25, 0, 10, -14, -34, -4, -4, 0
DATA -18, 13, 9, -22, -6, 10, -23, -20, -20, 10, 23, 4, 20, -35, 32, -20
DATA 19, -18, 16, -25, -10, 7, 15, -31, -14, 4, 6, -15, -20, -23, -20, 2
DATA -8, -47, 19, -14, 26, -22, -10, -28, -31, 6, 22, -3, 1, -45, -5, 3
DATA -37, -83, 12, -30, -11, 33, 23, 10, -3, -17, -36, -20, 1, -41, -13, 8
DATA 4251, 3297, 8624, 3113, 3066, 3381, 3410, -1569, 8726, 8056, -786, 7607, 1495, 3594, 5025, 6621
DATA 1, 87, -62, -8
DATA 39, 17, -7, 10
DATA 86, 23, 14, 5
DATA -1, 4, 10, 3
DATA -20, 14, -54, 29
DATA -33, -13, -61, 2
DATA 3, 44, 42, 48
DATA 0, 1, 19, 27
DATA 24, 17, 16, -54
DATA 40, 4, 48, 23
DATA -47, 22, -1, -41
DATA 41, -37, -13, 69
DATA -20, -30, 26, -11
DATA -12, -32, -7, 18
DATA 34, -48, 31, 12
DATA 9, 26, -22, -82
DATA 5908, 6807, 4195, 4600

PreflopNNData:
DATA -91, 115, -116, -137, -144, 294, -72, -138, 140, -296, -79, 292, 259, 31, -112, 102, -90, -191, -77, -102
DATA -9, -1, -5, -10, 5, 1, -9, -13, -15, 8, 1, 4, 7, 21, -16, -7, -9, 3, -13, 1
DATA 82, 198, 148, 168, 207, 75, 112, 184, -181, -171, 128, 96, 17, 62, 116, -142, 82, 230, 23, 159
DATA 228, -163, -5, 11, -90, -30, 96, -19, 120, -35, 63, -11, -62, -292, 128, 64, 209, -85, 298, 26
DATA 220, -228, 71, -48, -40, 96, 5, -9, -44, -29, -53, 27, 147, -160, 3, -8, 162, -46, 194, 13
DATA 0, -1, 0, -1, 1, -3, 2, -5, 0, 1, 1, 0, -1, 2, 2, -2, 1, 0, 0, -1
DATA -2, -2, -6, -20, 12, -37, -5, 1, 14, 56, -17, -35, -41, -5, 5, 16, -8, 26, -2, 0
DATA -7, -3, -1, -8, 8, 0, -2, 7, 4, 12, -7, 7, -11, 7, -3, 7, -5, -10, -3, 10
DATA -2, 17, -20, -44, 3, -38, -24, -7, 40, 58, -43, -7, -19, -19, -9, 41, -15, 25, -8, -29
DATA 1, -8, -2, -25, 9, -77, -2, -4, 4, 78, -23, -21, -42, 9, 14, 3, 2, 20, -4, 6
DATA -4, -3, -2, -2, 3, 7, 5, 9, 7, 12, -8, -5, -14, 12, -2, 3, -2, 0, -3, 2
DATA 2, -16, 10, 9, 9, -37, 9, 15, -2, 57, 5, -28, -43, 19, 12, -9, -1, 14, 2, 6
DATA -6, -3, -3, -8, 6, 9, -1, 10, 12, 14, -9, -3, -14, 6, -7, 11, -4, -1, -3, 3
DATA -24179, 9874, -6033, -2925, 2505, -15723, 556, -6268, 15985, 35270, 8188, -21225, -12254, 27509, 1328, 9805, -18922, -8284, -19640, -2786
DATA 11, -213, -241, -93
DATA -1, 125, 196, -113
DATA -3, -88, -164, -166
DATA 5, 100, 110, -175
DATA 7, -9, -146, -170
DATA -1, 101, -2, 446
DATA 6, -129, 65, -168
DATA -6, -9, 14, -137
DATA -12, -100, 36, 249
DATA 1, 5, -120, -328
DATA 3, -72, -105, -198
DATA 1, 102, 230, 297
DATA 1, 197, 92, 270
DATA -2, 204, -50, -163
DATA -3, -142, 86, -157
DATA 15, -162, 68, 283
DATA -10, -204, -226, -85
DATA -1, 87, 224, -167
DATA -3, -318, -134, -14
DATA -1, -95, -119, -164
DATA -238, 1784, 2862, 581

PostflopNNData:
DATA 63, 1, -45, -23, -2, -82, 24, -26, 77, 3, 63, 116, 62, 108, -58, -4, 43, 35, 49, 5, -41, 46, -10, -52
DATA 64, 56, -25, -59, -38, -33, -31, -18, 18, 45, 66, 55, 47, 68, -32, -12, 111, 94, 3, 2, -20, 78, 69, -69
DATA 3, -12, 20, -20, -9, 1, 0, 5, 26, 11, 4, -3, -18, 8, 1, -31, -13, 6, -1, 4, -4, 13, 9, -2
DATA 3, 125, -70, -97, -157, 35, 32, 11, 16, -46, 35, 174, -8, 4, 21, 1, -87, -124, -71, -106, -26, 161, 29, 103
DATA 3, -1, 24, -3, 4, 21, 11, -6, 25, 2, -2, -2, -3, -3, -25, 25, 2, 4, -30, -24, 0, 37, 36, -4
DATA -10, -21, -6, 33, -19, 12, 11, -8, 15, 14, -1, 4, -7, 10, 1, 8, -5, 4, 6, -23, 3, -8, 33, -6
DATA 3, 11, 1, -8, 4, 0, -1, -24, -7, -8, 14, -2, -5, -5, 4, 28, 9, 1, -4, 11, -1, 5, 33, 3
DATA -3, 28, -25, -30, 35, -23, 27, -39, 17, -37, -17, 132, 0, 55, 33, -24, 18, -26, -2, 33, 7, -25, 40, 9
DATA -1, 0, 0, 0, 0, 2, 0, -60, 0, 0, 0, 0, -1, 0, -1, 1, 0, 0, 1, -1, 0, -1, 17, -1
DATA -7, -15, 6, 9, -9, -4, 43, -9, 2, -6, -19, -5, 1, -13, 6, -8, -1, -3, 29, -8, 1, -21, 19, -7
DATA 0, 7, -15, 2, -3, -13, -35, -10, 1, 10, 5, 3, 16, 5, 6, -33, -11, -5, 5, 28, -13, -12, 46, 8
DATA -60, 16, 18, 41, -19, 35, 13, -28, -18, -27, -2, 3, 28, -42, -21, 26, 19, 7, 48, 24, -84, -29, 35, 13
DATA 2, 16, 1, 14, 2, -3, -2, -10, -1, -8, 3, 0, -4, -19, -7, -2, 1, 12, 13, -5, -4, -11, 14, 8
DATA -64, -9, 26, -14, -22, -13, -98, -41, -26, -18, -16, 4, 74, -10, 1, 4, -38, 43, 8, 18, 83, -8, 29, 29
DATA 0, 6, -13, -32, 19, 26, 5, -10, 3, 5, -1, 3, -12, -6, -15, 11, 13, 7, -3, -19, -1, -10, 2, -3
DATA -4, 21, -6, 1, -4, 11, -2, -21, -3, -8, 28, -14, -24, -11, 37, 25, 27, 15, 28, -1, 0, -33, 13, -7
DATA 3, 6, 27, 28, -6, 8, -3, -72, 6, -15, 32, 1, -1, 1, 15, 3, -11, 17, -10, -11, -1, 8, 32, -5
DATA 6694, 1647, 8281, 10946, 12909, 8078, 177, 1056, 307, 8748, 1364, 685, -195, -801, 9690, 3962, 6750, 3802, 1574, 6491, 2400, 6531, 8155, 6841
DATA 54, -35, -5, 92, -48, 26, 0, 18, -67, -98, -2, 19
DATA -17, 25, 30, -13, -14, -39, -31, 41, 37, 0, 7, -4
DATA -38, -31, -49, 18, 63, -27, 34, -18, -69, -10, 5, -37
DATA -61, -37, -42, 25, -47, 22, -4, 11, -44, 1, -18, 16
DATA -30, -10, -118, -38, -25, -13, -25, 26, -48, 25, -18, -4
DATA -11, -66, 38, 85, -4, -25, 2, -36, -48, -37, -37, -22
DATA 27, 34, -5, 6, -14, -22, -9, 6, 11, 19, 34, -61
DATA -34, -28, -2, -9, 62, -31, 13, 50, 10, -2, -7, 46
DATA -36, 21, 9, -24, -25, 65, -23, -22, 57, 16, -1, -19
DATA -28, -9, -73, -15, 3, -32, 39, 4, -24, 58, 40, 8
DATA 11, 70, -17, -2, 6, 11, 37, 32, 109, 0, 90, -19
DATA -28, 30, 43, 39, -21, 40, -56, -28, -22, 25, 8, -8
DATA 20, 14, -14, -14, 17, 20, 24, 31, 40, -33, 60, -35
DATA -23, 25, -28, -23, 13, -21, 29, 26, 38, -72, 32, 24
DATA -12, -47, 65, 0, -50, -38, -59, -76, -33, 93, -62, -67
DATA -27, -9, -14, -25, -46, 11, -44, -3, -10, -25, -14, 65
DATA -27, 6, -24, 23, 14, 17, 43, 36, -37, 52, 32, -30
DATA 13, 15, -71, -82, -5, 31, 34, 38, -69, -25, -10, -10
DATA -5, 17, -35, -11, 7, -2, 8, 53, 14, -81, 21, 4
DATA 27, -25, -62, 16, 11, 10, 32, 16, -63, -10, -12, -20
DATA 15, 28, 21, 27, 32, -18, -16, -25, 69, 89, 14, 4
DATA -39, 17, 21, -20, -19, -39, 0, 48, 36, 21, 8, -3
DATA -52, -18, -13, -61, -19, 3, -15, 4, -14, -3, -28, -66
DATA 20, -26, 50, 41, -33, 9, -54, -37, -31, -2, -10, 20
DATA 3383, 1470, 3080, 1881, 3105, 3170, 3048, 4050, 2839, 6907, 3362, 3406
DATA -9, -26, 6, -19
DATA 0, 60, 37, 35
DATA 0, -15, -85, -102
DATA 0, -95, -33, 14
DATA -7, 25, -20, -26
DATA 0, 94, 0, 19
DATA 0, -75, -6, 7
DATA 0, 17, 54, 19
DATA 0, 6, 83, 73
DATA 0, 11, -48, -102
DATA 0, 19, 69, 84
DATA -4, -10, -29, 45
DATA 0, -2347, 1586, 2250