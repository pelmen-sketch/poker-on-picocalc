CLEAR
OPTION EXPLICIT
OPTION DEFAULT INTEGER

CONST ColrBG     = RGB(0, 0, 0)
CONST ColrPanel  = RGB(0, 18, 8)
CONST ColrBright = RGB(40, 255, 110)
CONST ColrMid    = RGB(20, 170, 70)
CONST ColrDim    = RGB(10, 85, 35)
CONST ColrErrFg  = RGB(255, 60, 60)

CONST START_STACK   = 1000
CONST HANDS_PER_LVL = 6
CONST AI_TIME_MS    = 450
CONST NN_SCALE      = 128

DIM profIn(8), profH1(19), profRaw(7), oppState(3)
DIM profW1(19, 8), profB1(19)
DIM profW2(7, 19), profB2(7)

DIM memIn(11), memH1(19), memRaw(7), memState(3)
DIM memW1(19, 11), memB1(19)
DIM memW2(7, 19), memB2(7)

DIM brainIn(18), brainH1(27), brainRaw(11), brainState(5)
DIM brainW1(27, 18), brainB1(27)
DIM brainW2(11, 27), brainB2(11)

DIM pfTactIn(5), pfCtxIn(10), pfH1(31), pfGamma(31), pfOut(3)
DIM pfWT1(31, 5), pfBT1(31)
DIM pfWF(31, 10), pfBF(31)
DIM pfWO(3, 31), pfBO(3)

DIM kanLut(4, 8), postTactIn(10), postCtxIn(13)
DIM postH1(47), postGamma(47), postH2(23), postOut(3)
DIM postWT1(47, 10), postBT1(47)
DIM postWF(47, 13), postBF(47)
DIM postWT2(23, 47), postBT2(23)
DIM postWO(3, 23), postBO(3)

DIM momentum AS FLOAT
DIM sdMem, styleShock, memShock, pAggrMoves, aiBarrels, prevWetInt, wetInt, wetDelta, isNewHandFlag
DIM blockerInt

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
  FOR wi = 0 TO 8 : FOR wj = 0 TO 19 : READ profW1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ profB1(wj) : NEXT wj
  FOR wi = 0 TO 19 : FOR wj = 0 TO 7 : READ profW2(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 7 : READ profB2(wj) : NEXT wj

  RESTORE MemoryNNData
  FOR wi = 0 TO 11 : FOR wj = 0 TO 19 : READ memW1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ memB1(wj) : NEXT wj
  FOR wi = 0 TO 19 : FOR wj = 0 TO 7 : READ memW2(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 7 : READ memB2(wj) : NEXT wj

  RESTORE BrainNNData
  FOR wi = 0 TO 18 : FOR wj = 0 TO 27 : READ brainW1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 27 : READ brainB1(wj) : NEXT wj
  FOR wi = 0 TO 27 : FOR wj = 0 TO 11 : READ brainW2(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 11 : READ brainB2(wj) : NEXT wj

  RESTORE PreflopNNData
  FOR wi = 0 TO 5 : FOR wj = 0 TO 31 : READ pfWT1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 31 : READ pfBT1(wj) : NEXT wj
  FOR wi = 0 TO 10 : FOR wj = 0 TO 31 : READ pfWF(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 31 : READ pfBF(wj) : NEXT wj
  FOR wi = 0 TO 31 : FOR wj = 0 TO 3 : READ pfWO(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ pfBO(wj) : NEXT wj

  RESTORE PostflopNNData
  FOR wi = 0 TO 4 : FOR wj = 0 TO 8 : READ kanLut(wi, wj) : NEXT wj : NEXT wi
  FOR wi = 0 TO 10 : FOR wj = 0 TO 47 : READ postWT1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ postBT1(wj) : NEXT wj
  FOR wi = 0 TO 13 : FOR wj = 0 TO 47 : READ postWF(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ postBF(wj) : NEXT wj
  FOR wi = 0 TO 47 : FOR wj = 0 TO 23 : READ postWT2(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 23 : READ postBT2(wj) : NEXT wj
  FOR wi = 0 TO 23 : FOR wj = 0 TO 3 : READ postWO(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ postBO(wj) : NEXT wj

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
  LOCAL minPfScore, cA, cB, isPairOpp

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
      isPairOpp = (cardRank(cA) = cardRank(cB))
      IF pfScore52(cA, cB) >= minPfScore OR (isPairOpp AND ((mcSeed >> 16) AND 1) = 0) OR ((mcSeed >> 16) AND 7) = 0 THEN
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
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx3 = (mcSeed >> 8) MOD remCnt
      b3 = remDeck(idx3)
      DO WHILE b3 = p0 OR b3 = p1
        idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
        b3 = remDeck(idx3)
      LOOP
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx4 = (mcSeed >> 8) MOD remCnt
      b4 = remDeck(idx4)
      DO WHILE b4 = p0 OR b4 = p1 OR b4 = b3
        idx4 = idx4 + 1 : IF idx4 >= remCnt THEN idx4 = 0
        b4 = remDeck(idx4)
      LOOP
    ELSEIF boardCnt = 4 THEN
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx3 = (mcSeed >> 8) MOD remCnt
      b4 = remDeck(idx3)
      DO WHILE b4 = p0 OR b4 = p1
        idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
        b4 = remDeck(idx3)
      LOOP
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
FUNCTION EvalKAN(featIdx, rawVal)
  LOCAL v, idx, rem, y0, y1
  v = rawVal
  IF v < 0 THEN v = 0
  IF v > 127 THEN v = 127
  idx = v >> 4
  rem = v AND 15
  y0 = kanLut(featIdx, idx)
  y1 = kanLut(featIdx, idx + 1)
  EvalKAN = y0 + ((y1 - y0) * rem) \ 16
END FUNCTION

SUB UpdateProfiler(actTypeInt, betToPotInt, facedBetInt, poInt)
  LOCAL wi, wj, acc, cand, gate
  profIn(0) = (street * NN_SCALE) \ 3
  profIn(1) = actTypeInt
  profIn(2) = betToPotInt
  profIn(3) = facedBetInt
  profIn(4) = poInt
  profIn(5) = oppState(0)
  profIn(6) = oppState(1)
  profIn(7) = oppState(2)
  profIn(8) = oppState(3)

  FOR wj = 0 TO 19
    acc = profB1(wj)
    FOR wi = 0 TO 8
      acc = acc + profIn(wi) * profW1(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    profH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 7
    acc = profB2(wj)
    FOR wi = 0 TO 19
      acc = acc + profH1(wi) * profW2(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    profRaw(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    cand = profRaw(wj)
    gate = profRaw(4 + wj)
    acc = oppState(wj) + (gate * (cand - oppState(wj))) \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    oppState(wj) = acc
  NEXT wj
END SUB

SUB UpdateMemory(lastAggrInt, interceptInt, wetDeltaInt)
  LOCAL wi, wj, acc, potBbInt, cand, gate
  potBbInt = MIN(NN_SCALE, (pot * NN_SCALE) \ MAX(1, bbCur * 15))
  memIn(0) = (street * NN_SCALE) \ 3
  memIn(1) = lastAggrInt
  memIn(2) = interceptInt
  memIn(3) = MIN(NN_SCALE, (aiBarrels * NN_SCALE) \ 3)
  memIn(4) = MIN(NN_SCALE, (pAggrMoves * NN_SCALE) \ 3)
  memIn(5) = potBbInt
  memIn(6) = wetDeltaInt
  memIn(7) = isNewHandFlag
  memIn(8) = memState(0)
  memIn(9) = memState(1)
  memIn(10) = memState(2)
  memIn(11) = memState(3)

  FOR wj = 0 TO 19
    acc = memB1(wj)
    FOR wi = 0 TO 11
      acc = acc + memIn(wi) * memW1(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 7
    acc = memB2(wj)
    FOR wi = 0 TO 19
      acc = acc + memH1(wi) * memW2(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memRaw(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    cand = memRaw(wj)
    gate = memRaw(4 + wj)
    acc = memState(wj) + (gate * (cand - memState(wj))) \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memState(wj) = acc
  NEXT wj

  isNewHandFlag = 0
  wetDelta = 0
END SUB

SUB UpdateBrain
  LOCAL wi, wj, acc, fStyleShock, fMemShock, cand, gate
  IF styleShock < 35 THEN fStyleShock = 0 ELSE fStyleShock = styleShock
  IF memShock < 35 THEN fMemShock = 0 ELSE fMemShock = memShock

  brainIn(0) = oppState(0)
  brainIn(1) = oppState(1)
  brainIn(2) = oppState(2)
  brainIn(3) = oppState(3)
  brainIn(4) = memState(0)
  brainIn(5) = memState(1)
  brainIn(6) = memState(2)
  brainIn(7) = memState(3)
  brainIn(8) = fStyleShock
  brainIn(9) = fMemShock
  brainIn(10) = sdMem
  IF dealer = 1 THEN brainIn(11) = NN_SCALE ELSE brainIn(11) = 0
  brainIn(12) = (street * NN_SCALE) \ 3
  brainIn(13) = brainState(0)
  brainIn(14) = brainState(1)
  brainIn(15) = brainState(2)
  brainIn(16) = brainState(3)
  brainIn(17) = brainState(4)
  brainIn(18) = brainState(5)

  FOR wj = 0 TO 27
    acc = brainB1(wj)
    FOR wi = 0 TO 18
      acc = acc + brainIn(wi) * brainW1(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 11
    acc = brainB2(wj)
    FOR wi = 0 TO 27
      acc = acc + brainH1(wi) * brainW2(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainRaw(wj) = acc
  NEXT wj

  FOR wj = 0 TO 5
    cand = brainRaw(wj)
    gate = brainRaw(6 + wj)
    acc = brainState(wj) + (gate * (cand - brainState(wj))) \ NN_SCALE
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainState(wj) = acc
  NEXT wj

  styleShock = 0
  memShock = 0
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

  wetDelta = MIN(110, MAX(0, wetInt - prevWetInt))
  prevWetInt = wetInt
  IF wetDelta >= 38 THEN memShock = MAX(memShock, MIN(NN_SCALE, wetDelta * 2))
END SUB

SUB CalcBlockerScore
  LOCAL wi, ws, cTmp, flSuit, topBrdR, brMsk, fullMsk, rBit, kRun
  LOCAL bSuit(3)
  MATH SET 0, bSuit()
  blockerInt = 0
  topBrdR = 0
  brMsk = 0
  FOR wi = 0 TO boardCnt - 1
    cTmp = board(wi)
    bSuit(cardSuit(cTmp)) = bSuit(cardSuit(cTmp)) + 1
    IF cardRank(cTmp) > topBrdR THEN topBrdR = cardRank(cTmp)
    brMsk = brMsk OR cardBit(cTmp)
  NEXT wi

  flSuit = -1
  FOR ws = 0 TO 3
    IF bSuit(ws) >= 3 THEN flSuit = ws : EXIT FOR
  NEXT ws

  IF flSuit >= 0 THEN
    FOR wi = 0 TO 1
      cTmp = aiCard(wi)
      IF cardSuit(cTmp) = flSuit THEN
        IF cardRank(cTmp) = 14 THEN
          blockerInt = blockerInt + 95
        ELSEIF cardRank(cTmp) = 13 THEN
          blockerInt = blockerInt + 70
        ELSEIF cardRank(cTmp) >= 11 THEN
          blockerInt = blockerInt + 42
        ELSE
          blockerInt = blockerInt + 22
        ENDIF
      ENDIF
    NEXT wi
  ENDIF

  fullMsk = brMsk OR cardBit(aiCard(0)) OR cardBit(aiCard(1))
  fullMsk = (fullMsk << 1) OR ((fullMsk >> 12) AND 1)
  FOR wi = 0 TO 9
    rBit = (fullMsk >> wi) AND 31
    kRun = (rBit AND 1) + ((rBit >> 1) AND 1) + ((rBit >> 2) AND 1) + ((rBit >> 3) AND 1) + ((rBit >> 4) AND 1)
    IF kRun = 5 THEN
      IF straightLut(brMsk) = 0 THEN blockerInt = blockerInt + 64
      EXIT FOR
    ENDIF
  NEXT wi

  IF cardRank(aiCard(0)) = topBrdR OR cardRank(aiCard(1)) = topBrdR THEN
    blockerInt = blockerInt + 28
  ENDIF

  IF blockerInt > NN_SCALE THEN blockerInt = NN_SCALE
END SUB

SUB DecideAIAction
  LOCAL toCall, effStack, wi, wj, acc, gVal, targetBet, bestAct, canRaise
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
    eqInt = (pfScore52(aiCard(0), aiCard(1)) * NN_SCALE) \ 100
    pfTactIn(0) = eqInt
    IF dealer = 1 THEN pfTactIn(1) = NN_SCALE ELSE pfTactIn(1) = 0
    pfTactIn(2) = bbLeftInt
    pfTactIn(3) = poInt
    pfTactIn(4) = (MIN(streetRaises, 3) * NN_SCALE) \ 3
    pfTactIn(5) = momInt

    pfCtxIn(0) = memState(3)
    pfCtxIn(1) = oppState(0)
    pfCtxIn(2) = oppState(1)
    pfCtxIn(3) = oppState(2)
    pfCtxIn(4) = oppState(3)
    pfCtxIn(5) = brainState(0)
    pfCtxIn(6) = brainState(1)
    pfCtxIn(7) = brainState(2)
    pfCtxIn(8) = brainState(3)
    pfCtxIn(9) = brainState(4)
    pfCtxIn(10) = brainState(5)

    FOR wj = 0 TO 31
      acc = pfBT1(wj)
      FOR wi = 0 TO 5
        acc = acc + pfTactIn(wi) * pfWT1(wj, wi)
      NEXT wi
      acc = FloorDiv(acc, NN_SCALE)
      IF acc < 0 THEN acc = 0
      IF acc > NN_SCALE THEN acc = NN_SCALE

      gVal = pfBF(wj)
      FOR wi = 0 TO 10
        gVal = gVal + pfCtxIn(wi) * pfWF(wj, wi)
      NEXT wi
      gVal = FloorDiv(gVal, NN_SCALE)
      IF gVal < 0 THEN gVal = 0
      IF gVal > NN_SCALE * 2 THEN gVal = NN_SCALE * 2

      acc = (acc * gVal) \ NN_SCALE
      IF acc > NN_SCALE THEN acc = NN_SCALE
      pfH1(wj) = acc
    NEXT wj

    FOR wj = 0 TO 3
      acc = pfBO(wj)
      FOR wi = 0 TO 31
        acc = acc + pfH1(wi) * pfWO(wj, wi)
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

    IF targetBet < minRaiseTo AND bestAct <> 3 THEN targetBet = minRaiseTo
    targetBet = ((targetBet + 5) \ 10) * 10
    IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
    aiRaiseAmt = targetBet - aiBet
    IF (effStack - aiRaiseAmt) < (pot + aiRaiseAmt) \ 4 THEN aiRaiseAmt = effStack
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
        drawInt = drawInt + 15
        EXIT FOR
      ENDIF
    NEXT wi
  ENDIF

  CalcBlockerScore
  eqInt = INT(CalcMonteCarloEquity() * NN_SCALE)

  postTactIn(0) = EvalKAN(0, eqInt)
  postTactIn(1) = EvalKAN(1, blockerInt)
  postTactIn(2) = EvalKAN(2, wetInt)
  postTactIn(3) = EvalKAN(3, poInt)
  postTactIn(4) = EvalKAN(4, sprInt)
  postTactIn(5) = drawInt
  postTactIn(6) = (street * NN_SCALE) \ 3
  IF pfAggressor = 1 THEN postTactIn(7) = NN_SCALE ELSE postTactIn(7) = 0
  postTactIn(8) = (MIN(streetRaises, 3) * NN_SCALE) \ 3
  postTactIn(9) = momInt
  IF dealer = 1 THEN postTactIn(10) = NN_SCALE ELSE postTactIn(10) = 0

  postCtxIn(0) = oppState(0)
  postCtxIn(1) = oppState(1)
  postCtxIn(2) = oppState(2)
  postCtxIn(3) = oppState(3)
  postCtxIn(4) = memState(0)
  postCtxIn(5) = memState(1)
  postCtxIn(6) = memState(2)
  postCtxIn(7) = memState(3)
  postCtxIn(8) = brainState(0)
  postCtxIn(9) = brainState(1)
  postCtxIn(10) = brainState(2)
  postCtxIn(11) = brainState(3)
  postCtxIn(12) = brainState(4)
  postCtxIn(13) = brainState(5)

  FOR wj = 0 TO 47
    acc = postBT1(wj)
    FOR wi = 0 TO 10
      acc = acc + postTactIn(wi) * postWT1(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE

    gVal = postBF(wj)
    FOR wi = 0 TO 13
      gVal = gVal + postCtxIn(wi) * postWF(wj, wi)
    NEXT wi
    gVal = FloorDiv(gVal, NN_SCALE)
    IF gVal < 0 THEN gVal = 0
    IF gVal > NN_SCALE * 2 THEN gVal = NN_SCALE * 2

    acc = (acc * gVal) \ NN_SCALE
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 23
    acc = postBT2(wj)
    FOR wi = 0 TO 47
      acc = acc + postH1(wi) * postWT2(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH2(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    acc = postBO(wj)
    FOR wi = 0 TO 23
      acc = acc + postH2(wi) * postWO(wj, wi)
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
      sizeMult = 0.45 + (wetInt / 128.0) * 0.15
      targetBet = INT(pot * sizeMult)
    ELSE
      targetBet = pBet * 2 + INT((pot + toCall) * 0.25)
    ENDIF
  ELSE
    sizeMult = 1.05
    IF street = 3 AND toCall = 0 AND (eqInt > 96 OR blockerInt > 70) THEN sizeMult = 1.30
    targetBet = pBet + INT((pot + toCall) * sizeMult)
  ENDIF

  IF targetBet < minRaiseTo AND bestAct <> 3 THEN targetBet = minRaiseTo
  targetBet = ((targetBet + 5) \ 10) * 10
  IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
  aiRaiseAmt = targetBet - aiBet
  IF (effStack - aiRaiseAmt) < (pot + aiRaiseAmt) \ 4 THEN aiRaiseAmt = effStack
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
  TEXT 8, 9, "> PICOCALC_PKR // GAME.SYS V4", "LM", 1, 1, ColrBG, ColrMid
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
          
          UpdateProfiler 0, 0, 0, 0
          UpdateMemory 0, 0, wetDelta
          UpdateBrain
        ELSE
          btpInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
          styleShock = MAX(0, oppState(1) - 83)
          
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

   IF isNewHandFlag = NN_SCALE OR (street > 0 AND pBet = 0) THEN
    UpdateBrain
  ENDIF

  aiActOut = 0 : aiRaiseAmt = 0
  DecideAIAction

  IF street = 0 THEN PAUSE 160

  maxAiAdd = MIN(aiStack, (pBet + pStack) - aiBet)

  IF aiActOut = 0 AND callVal > 0 THEN
    IF isNewHandFlag = NN_SCALE THEN UpdateMemory 0, 0, wetDelta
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
    UpdateMemory NN_SCALE, 0, wetDelta
    IF street = 0 THEN pfAggressor = 1
    PlaySfx 1
    AddLog "AI_BOT raises to $" + STR$(aiBet) + "."
  ELSE
    IF isNewHandFlag = NN_SCALE THEN UpdateMemory 64, 0, wetDelta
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
  styleShock = 0
  memShock = 0
  pAggrMoves = 0
  aiBarrels = 0
  prevWetInt = 15
  wetInt = 15
  wetDelta = 0
  isNewHandFlag = NN_SCALE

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
    UpdateMemory NN_SCALE, sdBotSig, NN_SCALE
  ELSEIF aiBarrels >= 2 AND aiStrInt > 65 THEN
    sdBotSig = 0
    UpdateMemory NN_SCALE, sdBotSig, NN_SCALE
  ELSE
    UpdateMemory 64, 64, NN_SCALE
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
  oppState(3) = 118
  memState(0) = 13
  memState(1) = 64
  memState(2) = 109
  memState(3) = 64
  brainState(0) = 102
  brainState(1) = 109
  brainState(2) = 64
  brainState(3) = 64
  brainState(4) = 64
  brainState(5) = 96
  sdMem = 64
  momentum = 0.0
  logLine$(0) = "WELCOME TO PICOCALC HOLD'EM V4"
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
DATA -17, -34, 28, -14, 10, 34, 20, 17, -26, -8, -9, -54, 34, 56, -12, 10
DATA 39, 6, 13, 12, -29, -22, 4, 5, -29, 10, -9, 17, -54, -47, 39, 14
DATA -68, 6, 13, -7, -24, -5, 4, -19, 25, -88, -11, -14, 48, 23, -26, -20
DATA -34, -3, -14, -32, 11, 91, -37, -10, 82, -76, -7, 2, -5, 23, 44, 24
DATA -42, -7, 30, 44, 11, 32, -10, 29, -8, 19, 25, 26, -22, -49, 4, 22
DATA 13, -18, 21, -13, -24, 32, -44, 73, 17, 34, -19, -36, 34, 33, -15, -3
DATA 20, -102, -23, 64, 2, -3, 21, 4, 56, -1, -21, 42, -5, 1, 54, -4
DATA -36, -91, -57, 2, -49, 26, -8, 2, -20, -1, -7, 13, 1, -30, -46, -1
DATA -27, -3, 17, 0, 11, -32, 38, -37, 21, 21, 47, -64, 9, -1, -50, -17
DATA -7, -1, -35, 3, 8, -14, 19, 13, -24, 48, 44, 19, 54, 37, 17, 5
DATA 15, 21, -56, 50, 4, 18, -9, 81, 36, -15, -29, -27, 39, 4, -4, -14
DATA 10, -36, 17, 53
DATA 2742, 4280, 2203, 4611, 4771, 4294, 5669, 9621, 4466, 4295, 2863, 5720, 5835, 3022, 3594, 3241
DATA 3884, -231, 4694, 6211
DATA -10, 3, -15, -1, -55, 48, 14, -30, 12, -47, 25, 7, -69, 7, -42, 20
DATA 2, -10, 36, 12, -53, 36, 8, -31, 7, 36, 9, -72, 38, 34, 37, -61
DATA -2, -39, 7, -3, -27, -7, -49, -4, 6, -36, -5, -11, 0, 31, 14, 40
DATA -49, -93, -42, 3, 37, 8, 62, -3, 5, -26, 19, -19, 16, -38, -27, -24
DATA 18, 2, -24, -10, -6, 6, 42, -30, -28, 7, -112, 49, -33, -28, 23, -22
DATA 27, 7, 47, 17, -13, 41, -58, -27, 23, -33, 13, 6, -18, -15, 32, 96
DATA -50, -12, -50, -6, -25, -7, -78, -2, -32, 22, -12, 27, 0, 33, 60, 24
DATA 22, 79, -36, 1, 1, 18, 25, 22, 9, -21, -31, 6, 29, -9, -33, 33
DATA -77, 43, -13, -27, -31, 62, -79, 45, 103, 32, 30, 15, -132, -6, 159, -65
DATA -13, 31, 18, -15, -27, 1, -20, -59, 37, -35, 20, -39, -11, 47, 18, -38
DATA 9306, 7016, 7310, 7256, 9714, 11627, 7622, 10942

MemoryNNData:
DATA -67, -14, 1, -27, -23, -22, 7, 5, 0, 25, 12, -21, 56, -7, -29, 0
DATA -42, 13, -19, -35, -26, -15, 33, 31, 13, -29, -55, -24, -26, 10, 19, 47
DATA 7, -8, 59, -11, 15, 40, -231, -126, 72, 6, 12, 45, -51, -13, 18, -3
DATA -73, -51, -48, 53, 24, 25, 45, 13, 21, -61, -10, -15, 29, -33, 75, -47
DATA 20, 15, -13, -16, 33, -1, -11, -7, 34, -20, 18, 14, -6, -52, 28, -14
DATA 13, 15, 29, -15, 5, 50, 42, 30, -43, 21, 43, 1, -12, 3, -28, 7
DATA 16, 7, 8, -59, 35, -14, -33, -13, -2, -38, -18, -33, 23, -58, -48, 42
DATA -34, 11, -23, -20, -55, 53, 48, -12, 2, -54, -4, 18, 83, -12, -48, 0
DATA -28, -20, 76, -46, -14, -35, 26, -58, 22, 5, -44, 12, -10, -2, 47, -5
DATA -78, -20, 12, 19, 15, 17, 8, -31, 17, -34, -18, -3, -40, -78, -30, 75
DATA -15, -17, 14, -3, -11, -41, -18, -14, 2, 29, -19, -19, -22, 3, 29, -1
DATA -19, 1, 14, -7, -15, -38, -61, 12, -1, -40, -51, -28, -1, 10, 0, 2
DATA 3, 3, 5, 2, -35, 9, -8, 5, 20, -50, 13, 30, 34, 33, -1, 20
DATA -2, 29, -13, -16, -15, -20, 6, 9, -35, -23, 19, -32, 0, 3, 49, -28
DATA 0, -17, -26, -1, -5, -55, 20, -18, -4, 43, -19, 11, -42, 4, 9, -30
DATA 4807, 3676, 5248, 5211, 2206, 748, 2048, 8372, 9613, 8588, 2842, 3637, 3710, 5978, 1094, 8220
DATA 4093, 3926, 5926, 4097
DATA 40, 19, -31, 55, -15, -175, -31, -16, 13, 43, 20, -14, 21, -34, 34, -20
DATA -6, -12, 16, -4, 21, -137, -11, -11, -38, 50, 7, 27, 2, 86, -19, -20
DATA -61, -15, -32, -54, -32, -62, -31, 79, 10, -8, -35, 2, -16, 30, -1, -65
DATA -23, -8, -3, -8, -53, 20, -28, 25, -20, -28, -7, 6, -6, -61, 65, -61
DATA 35, 49, 2, -24, 6, -35, 122, -91, -8, 15, 26, -2, 30, 85, 71, -87
DATA -65, 53, 26, -17, -8, -21, 5, 18, 33, -1, -60, 67, 25, 75, 7, 1
DATA -16, 40, 72, 20, -8, 3, -26, -7, -6, -28, -5, 37, 19, -116, 51, -47
DATA -32, 63, -13, 15, 44, 58, -64, 92, 17, -1, -5, 23, 19, -59, 40, -109
DATA -13, -30, 44, -20, 7, 5, 6, -23, 87, 67, 31, -16, 42, -18, 5, 24
DATA -92, -5, 48, 7, 30, -41, 2, -16, -40, -2, -16, 33, 51, 57, 48, 20
DATA 8357, 8195, 8961, 7895, 10550, 7390, 12188, 7577

BrainNNData:
DATA 12, -40, 24, 50, 28, 34, 4, -21, 34, 8, 14, 38, 1, 24, -2, -8
DATA -7, -16, 1, 0, 8, 13, -33, -9, 5, 10, -64, 3, 104, -22, -11, 0
DATA 5, 19, 1, -37, -17, 38, -12, -7, 53, 37, -20, -8, -7, 9, -17, -7
DATA -35, -21, -40, -8, 24, 15, -46, 14, 104, -5, 3, -4, 37, 7, 24, -14
DATA -11, 0, -3, -17, 10, 31, -7, -14, 2, 6, -12, 3, -39, -21, 10, -10
DATA 3, -7, -26, 48, 39, -31, -63, -21, 5, 0, 16, -37, 26, -36, 21, 16
DATA 37, 5, 34, -14, -97, 16, 5, 26, -48, -11, 24, 42, -13, 10, -10, -41
DATA -43, -10, 8, 7, -4, 8, 29, -18, -24, 20, 13, 4, -19, 1, 12, 27
DATA -17, -12, 6, -36, -15, -9, 23, -32, -4, -18, -6, -8, -23, -16, 13, -58
DATA -14, -14, -7, 12, 23, -6, 30, 7, 10, -5, -63, 22, 59, 15, -55, 42
DATA 24, 2, 22, 75, -14, -17, -24, 9, -20, -26, 4, -8, 14, -6, 15, -29
DATA -64, 16, 6, -6, 6, 15, -24, 2, 55, 7, -56, 53, -18, -33, -34, -18
DATA 10, -11, 2, -8, 34, -49, -3, 1, 25, -2, -8, 33, 5, 27, 22, -33
DATA -36, 13, -62, -56, -12, 42, -11, -17, 26, -10, 38, 0, 23, -8, 17, -29
DATA 32, 36, -42, -29, -69, 8, 6, 12, 53, -113, -28, -19, -3, 25, -21, 12
DATA 13, -18, 38, 16, -36, -40, -19, -20, 52, 21, -91, -26, 12, -7, 46, -70
DATA 9, -59, -50, -63, 9, 6, -82, 22, 27, 44, -25, -16, -42, -25, -69, -58
DATA 0, -10, 50, -40, 7, 57, 26, -14, -18, 29, 15, -15, -74, 36, -51, -44
DATA 45, -45, 7, 5, 1, -14, -20, 67, -11, -12, -17, -2, -14, -21, 39, 12
DATA 7, 11, -39, -5, 69, 22, 3, -1, -6, 34, 2, 22, 3, 1, 3, 14
DATA 13, 11, 17, 27, -2, -7, -24, -1, -31, 0, 1, -2, -18, 32, -24, 15
DATA 9, -19, 7, -7, 0, -2, 11, 3, -3, -11, 3, -11, -1, 0, 41, 22
DATA 1, -7, -32, -37, -23, 5, -9, -48, -12, 29, 46, -23, 61, 25, -16, 17
DATA -13, -15, -17, -14, 23, 5, -29, 26, -15, -10, -9, 18, 16, -10, 7, 24
DATA -45, 9, -10, -4, -9, 13, 33, 22, -26, -2, 24, 6, -19, 22, -37, -11
DATA -42, -19, 33, 43, 1, -14, -18, -5, 4, 4, -47, -39, -5, 37, 28, -3
DATA 47, -33, 24, -19, 21, -11, -3, 5, 23, -10, 23, -3, 27, -7, -17, 22
DATA 34, -19, 24, -9, 14, 50, -3, -4, -26, 26, 16, 0, 15, -22, -30, -38
DATA 33, -38, -5, -32, 27, -31, 39, -2, 46, 13, -32, -26, -19, 10, -10, -1
DATA -42, -4, -17, -26, 9, -9, -32, 39, -15, -11, -33, 31, 4, 6, -15, 12
DATA -9, 4, -21, -39, 45, 24, -19, -29, -1, 6, 2, -15, 3, -18, -2, 5
DATA 21, -7, 0, -31, 0, 1, 59, 27, 50, -49, 42, 0, -20, -9, -17, 25
DATA -15, 4, -10, 27, -62, 3, 118, 9, -13, 55, 16, 6, -4, -34, -36, 30
DATA -37, 10, -14, 33
DATA 4267, 2370, 6046, 5629, 5450, 3447, 6053, 3597, 2514, 7731, 7728, 2370, 4995, 2205, 2717, 2865
DATA 5267, 4272, 4021, 4840, 2471, 8889, 2638, 986, 2590, 4200, 3820, 5753
DATA -7, 3, 8, 4, 49, -11, -6, 6, 19, 19, -68, 37, -27, -27, 4, -5
DATA 25, -8, -25, 0, -17, -40, 8, -4, 18, -36, 0, -5, 79, -27, 52, 29
DATA 33, -2, 13, -31, -1, 22, 7, 41, 40, -25, 55, 3, 58, -26, 59, -42
DATA 17, 10, -46, 21, 35, -10, 24, -15, -26, 31, -57, -25, -18, 20, -17, 16
DATA -29, 21, -21, -26, -8, 27, -34, 0, -5, 7, 1, 13, 18, -4, 2, -1
DATA -47, -3, -38, -33, -36, -31, 23, 10, -26, -2, 43, -9, -21, -30, 35, -14
DATA -23, 2, 4, -1, 29, 4, 30, 67, 34, -3, 4, 4, 47, -6, 6, 5
DATA 4, 0, -51, 38, 40, 41, 12, -31, 16, 40, -50, 8, -7, 10, 50, -29
DATA -121, -5, -8, 51, -13, -35, 39, 9, 41, 22, -5, -57, -20, 13, -22, 109
DATA 13, -13, -14, -16, 16, 7, -10, 49, -100, 34, -72, -32, -28, -37, -6, -4
DATA 54, -5, 21, 39, -18, -6, -30, 16, 0, 1, 116, 3, 40, -4, -3, 22
DATA -71, 58, 10, 61, -14, 33, 37, -22, -25, -26, 29, -17, -24, 23, -11, -33
DATA 2, 1, 5, -10, -30, -48, -35, -3, 2, -2, 46, -168, 2, 33, -5, -14
DATA -14, -5, -5, -16, 96, -6, 4, 122, 16, -4, -20, -29, 4, -35, 10, 21
DATA -35, -7, 8, 36, -1, 7, -16, -9, -15, 34, 18, 10, 20, 22, 12, 95
DATA 16, 31, 8, 37, -10, 62, 2, 26, -25, 55, -2, -29, 57, 13, -25, 18
DATA 13, -11, -61, -19, -35, 6, 5, -102, -2, -35, -47, -24, 24, -1, -31, 36
DATA -45, -4, -22, -21, -3, 1, 22, -12, 15, 31, -5, -33, 83, 17, -10, 12
DATA -32, 16, -31, -17, 6, -25, 37, -54, 21, 11, -13, -38, 15, -9, 7, -5
DATA -3, -28, 39, 5, 24, -4, -43, -20, -1, -1, -1, -4, 59, -2, -6, -2
DATA 10, 15, 69, 29, 22, 21, 83, -3, -19, 5, -17, -30, 44, -17, 6, 11
DATA 9410, 9811, 6636, 8320, 9448, 7501, 10217, 12348, 7574, 12071, 10206, 11769

PreflopNNData:
DATA 21, 67, 278, -93, -31, -146, -136, -208, -101, -54, -120, -65, -66, -178, 60, 24
DATA -87, -40, 29, 33, 134, 99, 39, 115, -124, -82, -86, -43, -164, -135, -128, -91
DATA -2, 4, 2, 2, -10, 4, -13, -10, -3, 1, 0, -11, 1, 7, 7, 4
DATA -8, -2, -1, 0, -1, 0, -5, -1, 1, 7, -5, -2, -5, 0, -4, -3
DATA -21, 136, 14, 86, 7, -6, -14, 36, 111, 193, 140, 62, 50, -119, -56, 13
DATA 31, 57, -215, -250, 102, -92, -33, 64, -69, 86, 87, 71, 111, -57, -8, 212
DATA -108, -335, 30, -83, 347, -2, -244, 94, -29, -76, -62, 129, 17, -14, 123, -451
DATA -3, 297, 14, -1, -9, 63, -24, 90, 24, 17, 62, 24, 36, 24, -110, -177
DATA -67, -167, -27, -55, 94, -19, -168, -73, 23, 11, -29, -6, 0, 24, -110, -59
DATA 99, 88, -11, -5, 38, -37, 15, 118, 103, 63, -32, 134, -41, 9, -96, -85
DATA 0, 0, 1, 0, 0, 1, 0, 2, 0, 0, 0, 0, 1, 0, 1, 0
DATA 0, 0, 0, -1, 0, 0, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0
DATA 11523, 19117, -2715, 6983, -18520, 19333, 46902, 17974, 119, -18305, -409, 2168, 3312, 35231, 10875, 31608
DATA 1961, -24266, 32764, 36990, -16499, 4633, 7634, -28255, 12290, -7124, -3195, -13041, 2919, 10946, 30552, 13569
DATA 53, 35, 49, -24, 65, 0, -22, -24, -17, 47, -17, -16, 27, 9, 21, 24
DATA 10, 58, 14, 23, -7, 18, 1, 43, -5, 127, 29, -43, 47, -102, 5, 16
DATA 49, 42, 18, 38, 20, 55, 180, -63, 43, 7, 20, 22, 40, 36, -28, 23
DATA -12, 38, 26, 72, -120, 72, -19, -122, 39, -74, 21, 42, -64, 92, 42, -36
DATA 30, 43, 48, -31, 37, 3, -17, -11, -18, 24, 6, -3, 27, 20, 13, 22
DATA 10, 15, 19, 20, -6, 6, 11, 50, -21, 23, 18, -22, 18, -35, -7, 23
DATA 28, 35, 20, -9, -22, 55, 42, -118, 2, -29, 26, -12, 31, 99, 86, 48
DATA -13, 34, -5, 7, -89, 12, 81, -23, -23, -152, 35, 147, -123, 35, -9, 95
DATA 58, 27, 21, -5, 40, 1, 5, 2, -8, 51, -1, -3, 34, 23, 2, 46
DATA 4, 38, 23, 10, -1, 9, 6, 3, -1, -3, 23, -1, 9, -4, 3, 11
DATA 13, 47, 38, 35, 41, 114, -80, -106, 37, 44, 55, -5, 42, 34, -100, 41
DATA 62, 8, 30, 64, -189, 65, -62, -101, 9, 4, 26, 109, -75, 62, 52, 83
DATA 25, 18, 29, -5, 42, -1, 5, 4, -5, 16, -1, -3, 40, 22, 3, 37
DATA 2, 48, 50, 20, 1, 8, 7, 5, -1, 3, 36, -3, 3, -5, 6, 13
DATA 13, 39, 17, -6, 34, 0, 4, 4, -3, 40, 4, -2, 15, 24, 4, 24
DATA 0, 19, 12, 20, -1, 9, 5, 3, -3, 1, 36, 6, 1, 1, 3, 22
DATA 12, 28, 37, 46, 80, 65, 96, 16, 61, 45, 17, 14, 31, 110, -10, 27
DATA 2, 40, 51, -34, -102, 33, -22, -74, 45, 43, 29, 17, -16, 36, 80, 6
DATA 34, 19, 41, 2, 24, -5, 5, -6, -8, 22, 4, 4, 39, 22, -4, 1
DATA 0, 24, 86, 43, 3, 17, 20, 12, -3, -7, 28, -1, -6, 8, -1, 21
DATA 21, 30, 46, 3, 14, 1, 9, 2, -5, 36, 0, -1, 34, 10, 0, 38
DATA 2, 18, 31, 13, -1, 10, 8, 3, 2, 5, 22, 1, 2, -7, 3, 18
DATA 21470, 21390, 20187, 19168, 22461, 3557, 19799, 32388, 22388, 21229, 22347, 19117, 22182, 9780, 34973, 20737
DATA 24487, 21844, 20532, 20093, 49337, 20560, 28680, 46558, 25737, 27193, 21307, 15358, 24447, 20653, 14181, 21684
DATA 1, -135, -346, 150, 0, 79, 438, -118, 0, -99, -155, -362, 1, 118, 179, -95
DATA 0, -513, 77, 193, 0, -54, 5, -370, 0, -286, -290, -387, 0, 12, 26, -260
DATA 0, 74, -154, -132, 0, 76, 236, -353, 0, 56, 220, -174, 2, -201, 78, -74
DATA -2, -30, -1, -201, 1, 36, -79, -507, 2, -70, 172, 297, 1, 504, 8, -141
DATA 1, -154, 135, -88, 0, -277, -432, -96, -16, 38, 67, 510, 14, 29, 82, 464
DATA 0, 57, 92, 854, 0, 120, 322, 307, 0, 70, 225, 416, -1, 137, 610, 824
DATA 0, -63, -409, 169, 0, -25, -224, -82, 0, -27, -94, -162, 1, -53, -225, -190
DATA 0, 10, -109, -224, 0, -5, 194, 139, 0, -210, -108, -347, 0, 20, -233, -73
DATA -138, 4645, 11023, 13205

PostflopNNData:
DATA 0, 0, 2, 9, 13, 20, 111, 128, 128, 33, 33, 32, 33, 42, 48, 53
DATA 57, 61, 22, 22, 23, 23, 31, 36, 40, 43, 46, 0, 0, 20, 54, 89
DATA 123, 128, 128, 128, 64, 50, 48, 49, 48, 49, 49, 49, 49
DATA 144, -50, 46, -14, -119, 53, 10, -19, -113, 84, -23, -104, 62, -31, -46, -32
DATA 26, -16, 14, 76, -38, 29, 12, 68, -22, -135, -26, -47, 10, 83, -151, -106
DATA 52, -2, -67, -32, 71, 3, 67, -212, -35, 2, 8, -33, 7, -39, 88, -295
DATA 17, 6, 31, 11, 7, -23, 16, 17, -13, 15, 6, 28, -26, -13, 11, -3
DATA -29, 20, -45, 4, 12, -6, 18, 6, 31, -16, -1, 19, 7, -10, -2, 27
DATA 23, -18, 19, -7, 17, -1, -10, -2, -38, 0, 78, -3, -30, -19, -9, -148
DATA 13, 13, 2, 13, 7, 17, 54, -18, -9, 4, -7, 1, -6, -50, -24, 11
DATA 26, 34, -6, -16, 14, 55, -24, 1, 2, -4, 19, -4, -10, 18, -10, 5
DATA -27, -8, 4, -13, -4, 5, 3, 5, 7, -130, 1, 11, 59, -19, 7, 2
DATA -65, -37, -69, -44, 1, -15, -28, -47, 76, -35, -58, -37, 2, -36, -6, -173
DATA -19, -88, -54, -1, 24, -187, 20, -3, -6, -203, -42, -42, 185, 14, -6, -15
DATA 23, 96, 17, 6, -5, 13, -5, 1, 33, -32, -8, 23, 101, 1, -7, 1
DATA 17, -5, 1, 20, 28, 20, 42, -16, -34, -3, 2, 65, -1, -45, 12, -12
DATA -23, -11, 30, -21, -8, -26, -18, -9, -21, -11, -4, 36, 3, -29, -104, 11
DATA -33, -14, -24, 8, 11, -21, -30, -19, 14, 10, 3, 5, -26, 33, 6, -22
DATA -22, -125, 27, -5, 5, -172, -49, -4, 12, -18, -80, -39, 20, 9, 18, -5
DATA 267, 53, -139, -46, -118, 59, 95, 65, -27, 2, -70, -106, -35, 90, -14, -6
DATA 50, 72, -135, -76, 79, -263, 52, 6, -72, 7, 101, -140, 62, -62, -7, -18
DATA -3, 6, 1, 3, 0, 53, 47, 17, 15, 10, 13, 27, 29, -26, 4, -5
DATA -31, -8, -5, 58, 22, 10, 5, -14, -8, -2, 13, 9, 5, -4, 1, 1
DATA 6, 23, -3, -74, -37, -52, 0, 1, -10, -12, -45, 1, 1, -8, -14, 55
DATA 1, 0, 0, 0, -13, 1, -7, -2, 0, -9, 0, -2, -3, 2, 4, 0
DATA -1, 1, 1, -16, -1, 1, 10, 3, 7, 0, 1, 1, -1, -1, 0, -3
DATA -1, -13, -1, 33, -1, 0, 1, 0, 3, 0, 1, -8, 8, -2, -1, 0
DATA -27, 10, 9, -23, -15, -7, -22, 6, 22, -11, -149, 8, -10, 25, -23, -45
DATA 18, -173, 34, 6, 3, -131, 47, -6, -45, 39, -4, -5, 249, -11, 9, -30
DATA -13, 14, -9, -15, 6, -2, 1, 1, -18, -70, -6, -13, 38, -2, 23, -2
DATA 4, 0, 4, 6, 1, -1, 0, -1, -8, -2, 16, -2, -6, -2, -4, 3
DATA -3, -9, 0, -2, -5, -2, -18, 0, 10, -1, -4, 2, 4, 0, -1, 9
DATA 0, 2, 1, 0, -1, 0, 0, 0, 6, 0, 0, -1, 10, -1, -4, -1
DATA 7, -2, -5, 8, 9, 2, -5, -4, -10, 5, 4, 4, 7, -6, 9, -62
DATA 0, -3, -3, -3, 6, -1, 0, 4, 19, -1, 16, 1, -5, -1, 51, 12
DATA 8, -5, 0, 0, 0, 0, 0, 0, 2, 0, -2, -3, -11, 1, 0, 0
DATA 5004, 7366, 4380, 9141, 3288, 5158, 6525, 4054, 4303, 3305, 3047, 9621, 2405, 2920, 5110, 5518
DATA 4057, 4352, 5478, 20, 4054, 4839, 2264, 2537, 4346, 4347, 4922, 6088, 4025, 2101, 2069, 6769
DATA 1477, 2942, 7443, 3092, 2805, 6693, 1293, 4877, 7230, 4266, 1720, 5513, 2743, 6566, 2264, 349
DATA 10, 11, -24, -2, -11, 35, 31, 7, 7, 11, 20, 1, -14, -4, -6, -6
DATA 3, 11, -5, -1, 21, -9, -9, 9, -31, -43, 14, 10, -1, 11, 9, 23
DATA -3, 9, 25, 17, -6, 11, 56, -3, 17, -9, 9, 10, -31, 6, -3, 8
DATA 5, 6, 19, -1, 12, -5, 1, 8, 24, 15, -34, 3, 2, -5, -10, -4
DATA 12, 34, 1, 10, 36, 16, 35, -8, 13, 34, 13, 15, 14, 10, 1, -9
DATA 25, -29, 26, 11, -4, 9, 1, 0, -8, -15, -1, 14, -12, 3, 13, 17
DATA 22, -75, 24, -14, 3, 33, 8, -14, 4, -12, 7, -27, 7, -14, -62, -28
DATA -34, -25, 6, -12, -3, -19, -29, 11, 3, -10, -4, 88, -19, -25, -77, 84
DATA -5, -14, 7, 54, 10, -20, 20, -15, -40, -2, -40, -10, -27, 22, -24, 49
DATA 4, 8, -2, -1, -8, 2, 18, -4, -6, -4, 2, 0, 2, -11, -1, -4
DATA 4, -2, 0, 2, 7, 2, 2, 10, 2, 0, 1, 5, -1, 2, -1, -4
DATA -16, 2, 12, 2, 7, 12, -6, 13, -5, -11, 0, 18, -1, 17, 3, -10
DATA 4, 11, -2, -1, 4, 22, 3, -7, 5, -3, 4, 3, 2, -32, -1, 3
DATA 1, 4, -4, 7, -4, 5, -2, -9, -2, 10, -6, 2, 0, 3, -3, -9
DATA 18, 1, 21, 42, -11, -6, 46, 9, -11, 11, -77, -1, -7, 11, 2, -4
DATA 11, 10, 3, -3, -3, -4, 18, -14, -5, -7, 11, -1, 4, -30, -10, -8
DATA 2, 4, -2, 0, 8, -3, 8, 5, 20, 40, -21, -5, -2, 7, -12, 2
DATA -17, -13, -5, -89, 0, -2, 8, 13, 5, -5, -4, 13, 5, 26, 2, 25
DATA 9, 15, 6, -1, -12, -1, 7, -3, -2, 2, -9, 3, -4, -9, -5, -7
DATA 5, 5, 3, 0, 6, 7, 7, 13, 7, 1, 4, 9, -8, 11, 7, -5
DATA -4, -11, 18, 6, -2, 17, 8, 21, 1, -15, -3, 20, -6, 5, 7, 9
DATA -35, 40, -9, -163, 36, -17, 35, 29, 11, -36, -60, 10, 23, -32, 21, 29
DATA 28, -22, 19, 5, -22, 40, 9, 2, -84, 40, -8, -65, -4, 18, 34, -106
DATA 1, -12, 11, -47, 6, 8, 10, 50, 22, 0, -35, 5, 45, -34, 21, 10
DATA -8, 8, 3, 21, 1, -38, 0, -17, -5, -42, 5, -70, 0, -4, -49, -60
DATA 3, -29, -3, 13, 9, -12, -30, 1, 10, 18, 12, 8, -172, -19, -5, -28
DATA -3, -38, -9, 4, 17, 2, 45, -5, -17, -1, 12, -14, -14, 9, -10, 29
DATA 5, 6, -2, -1, -6, 5, 12, -16, -7, -2, -2, 2, 0, -26, -10, 0
DATA -1, 0, 7, 0, 3, -3, -8, 3, -11, -4, -1, -4, 3, 4, -1, 2
DATA -2, -6, 11, 4, 4, -5, 8, 12, 15, -12, 1, 4, 7, 11, -6, 34
DATA 5, 6, 8, -1, -7, -1, 39, 11, -3, 5, -3, 1, -6, -13, -11, -4
DATA -3, -4, -1, -2, 3, -6, -2, 2, -7, 7, 1, -3, -1, 8, -4, 1
DATA -1, 0, 7, 2, -1, 10, 54, 11, -3, -13, 4, 23, -2, 1, 3, 11
DATA 20, 18, -40, -1, 0, 16, 8, -6, 2, 6, 21, 7, -25, -28, 0, 0
DATA 12, 18, -6, -15, 46, -5, 17, -9, -11, -4, -2, 14, -1, 23, 16, -3
DATA 27, 13, 1, 2, 3, 30, 24, 12, 27, -3, 10, 24, -33, 18, -3, 25
DATA 8, 1, 9, -2, 3, 3, 32, 5, 10, -15, 1, 4, 12, 26, -10, 3
DATA 5, 7, -4, -3, 6, 9, -11, -8, -11, 14, -2, -5, -1, 2, -8, -1
DATA -3, -6, 4, 2, 11, -1, 36, 11, 5, -9, 4, 3, 8, 28, 13, 18
DATA 8, 0, -17, -1, -4, -2, 19, -14, -4, -3, 4, 0, 2, -22, 10, 2
DATA 9, 4, 4, -2, 3, -3, 3, 22, -2, 3, -2, 12, -2, -7, 8, -9
DATA -24, 2, 8, -8, 8, 18, 41, 9, -11, 287, 0, -2, -6, 17, 2, 27
DATA 18818, 17881, 16722, 11573, 16702, 19942, 20863, 15791, 18226, 16614, 14897, 16885, 15845, 15180, 15936, 17097
DATA 17013, 16041, 16938, 14995, 14139, 20050, 14670, 17511, 14171, 19583, 15428, 15492, 11625, 17796, 15718, 14813
DATA 16622, 16143, 18475, 18136, 17902, 18957, 20025, 19884, 17205, 6517, 15555, 16801, 16818, 19728, 15626, 19795
DATA 4, -51, -14, 7, -33, -27, 71, 18, -48, -70, -23, 7, 17, -8, -12, -13
DATA 27, -18, -8, 0, 16, -42, -8, 20, -24, -107, 16, -18, 5, 37, 5, 39
DATA -52, 4, -41, 9, -29, -17, -12, -32, -21, 5, 6, 13, 31, 35, -3, 50
DATA 6, -30, -31, -12, -10, -22, 68, 11, 4, 13, -2, 4, 21, 7, 4, -28
DATA 25, -19, 7, -18, 22, -30, 48, -28, -12, 25, 33, 3, 48, 81, -42, -27
DATA 37, 14, -16, -22, -48, 12, -2, -17, -23, 24, -64, 5, -19, 2, -29, -16
DATA 16, 28, -25, -3, -12, 36, 16, 0, 16, 17, -30, -19, 12, 0, -22, 63
DATA 1, -13, 22, -33, 5, 46, -22, -6, 41, -47, -28, -35, -23, -24, 20, 13
DATA -1, -2, -14, -9, -2, -28, -42, -8, 2, -1, 2, 40, 8, -28, 1, 6
DATA 28, -59, -13, 20, 1, 14, 32, 26, -6, 36, -53, -16, 2, -1, -25, -23
DATA -39, -19, -27, 3, 2, 23, 17, 14, -15, -3, 28, -36, -9, 7, 69, -22
DATA -12, 50, -7, -22, 0, -8, -32, -17, 11, 30, 4, 10, 56, 10, -13, 5
DATA -46, 44, 25, 61, -14, 20, -81, -3, 16, 8, 4, -15, -40, 0, -30, 57
DATA 5, -22, 49, 1, 17, 39, -36, 19, -11, 18, -32, 30, -29, -25, -16, 16
DATA -2, -12, -42, 27, 21, 4, 24, -47, 3, -20, -18, 9, 52, -16, -15, 7
DATA 4, -27, -27, -5, 40, 22, 9, -5, 9, -16, 5, -21, 22, -9, -9, -71
DATA 35, -56, 3, 10, 56, -6, 28, 5, -1, -62, 19, -3, 7, -39, 51, 0
DATA -26, -7, 3, 3, -8, -19, 0, 40, 41, 39, -87, 10, -12, 0, 0, -5
DATA 9, 28, 37, 50, -18, -8, 11, -40, -14, -14, 2, -4, -32, 10, 35, -44
DATA 14, -20, -1, 23, 36, -57, 21, -17, 2, -15, -22, 10, 28, -29, 5, 9
DATA 20, -12, -44, -12, 16, -8, -4, -7, 8, 11, -1, 25, 29, 14, -31, 13
DATA -8, 1, -17, -17, -10, 14, 3, 5, 37, 26, 0, -46, -10, 23, 1, -17
DATA -13, 12, -85, 28, 20, -5, -12, -4, -9, -6, -53, -53, -1, 13, 19, -1
DATA 28, 14, -4, -6, -23, -10, 53, -39, -24, -5, -17, 40, 67, -9, -56, -23
DATA 41, 12, 15, 25, 4, -24, 15, -4, 41, 59, 10, -28, -12, 26, -31, -9
DATA 16, 6, -5, 17, 15, 34, 16, -29, -16, -43, 32, -128, -16, -10, -10, -36
DATA -9, 34, 2, -20, 16, -3, 22, -58, -44, 24, 0, 19, -40, 4, 49, 11
DATA 8, -15, 4, -35, -11, 18, 84, -5, -20, -51, 38, 18, -3, 45, -5, 2
DATA -10, -9, -5, 6, -15, -39, -23, 22, -30, 21, -10, -7, 15, 13, -35, -5
DATA -17, -66, 16, -7, 9, -52, 12, -36, 9, 13, -18, -27, 8, -23, -3, -8
DATA 3, -30, -11, 15, 22, 7, -1, 46, 0, 18, -17, -29, -14, -46, -21, -27
DATA 39, 27, 19, 22, 35, -25, -18, 24, -14, 19, -3, -93, -18, 3, -85, -7
DATA 23, -9, 11, -35, -4, -52, 15, 19, -54, -18, 28, 10, 109, 3, -13, -35
DATA -23, 3, -11, 20, -7, 33, 5, -15, -1, -34, 45, 8, 18, -4, 20, 32
DATA 36, -20, -11, 14, 24, -7, -44, -18, -22, 9, -5, 34, 14, 10, 25, -3
DATA 67, -58, -6, 40, 31, -3, -24, -1, 6, -19, 16, -58, -9, -59, 44, -36
DATA 3, -3, -40, -15, -16, -14, -8, 7, -46, -12, -25, 41, 63, 2, 39, -9
DATA 29, 58, -18, -17, -2, 6, -5, -4, -113, -27, -25, 26, -4, 20, -39, -2
DATA 87, -4, -12, 33, 44, 29, 5, -40, 3, 19, -15, -15, -27, 8, -55, 20
DATA 31, -31, -47, 27, -13, 27, 14, 4, -38, 3, -1, -41, -37, -10, -38, -24
DATA 23, -23, 0, -39, -6, 44, 28, -14, 9, -60, -39, -3, 32, -64, 19, 9
DATA -73, 27, 13, 11, 1, -31, -25, 26, -2, -19, 75, 44, 44, -4, 25, 35
DATA 8, -8, 4, -11, -5, -51, -13, 7, 6, -11, -21, 13, 27, 9, -1, 62
DATA -18, -16, -115, -14, -39, 11, 24, 14, 28, 74, -11, 37, -26, 15, 39, -2
DATA 12, -31, -26, -49, -26, 17, -16, -20, -19, -2, -28, 20, -30, -83, 17, -23
DATA 4, 57, 15, -45, -19, -20, -43, 1, -49, 35, 28, 41, 55, 4, -4, -5
DATA -47, -13, 15, 24, 35, 21, -1, 33, 51, 1, -12, -3, 31, -47, 35, 17
DATA 13, 3, 10, 23, 67, 8, 9, 51, -20, -13, 41, 31, 19, 33, 48, 16
DATA -11, 14, -17, 26, 17, 26, -14, -6, 63, -11, 51, -28, -26, -8, 8, -15
DATA 24, -11, 15, -10, -14, -65, 12, 2, 20, 29, -4, -11, -20, 6, -46, 17
DATA 16, 9, -10, 4, -19, 8, -19, 22, 3, -39, 23, 30, -73, -16, -23, -22
DATA 54, -43, -35, 8, -23, 2, -52, -24, 95, 19, -24, 8, -12, 26, -12, 11
DATA 9, 24, -34, 35, -2, -8, 34, -25, -45, -62, -22, 23, -30, 6, 1, -7
DATA -9, -34, 22, 8, 51, -55, -20, 11, 53, -7, 5, 26, 6, -1, -16, 52
DATA -21, 47, 15, 9, -44, -21, 31, -21, 26, -22, 1, -12, 35, 32, 5, -44
DATA 12, -20, 16, 70, -25, -47, -13, 8, -34, -38, -23, -26, -26, -6, -34, 20
DATA -72, 6, 21, -47, -47, 44, 8, -1, -25, 6, 6, 25, -51, 2, 2, 15
DATA -27, 83, -52, -16, 61, -39, 61, -16, -12, -57, -8, -36, -51, 0, -11, -37
DATA 11, -2, 8, 19, 11, -23, 31, -12, 34, 60, -42, -75, -21, 48, -59, 139
DATA -136, 55, 7, 18, 6, -14, 12, 56, -68, -19, 23, 22, -46, 48, -28, 84
DATA -23, -73, -13, -52, -8, 21, -22, 15, -46, 34, 7, 10, 26, 45, 10, -16
DATA 22, -57, 7, 1, -25, -18, -36, 5, -172, 4, -54, 19, 3, 40, -74, 37
DATA -2, -25, -17, 68, 208, 3, 28, -7, 97, 51, 19, 36, -24, 2, 22, -39
DATA -71, 9, 5, -11, -20, 46, -20, 35, 3, -12, -1, 28, 51, -5, -18, -7
DATA 16, 22, -19, 4, -12, -2, 37, -17, -14, -66, -19, 8, -49, 11, 18, -28
DATA 3, -11, 1, 6, 13, 13, -24, 22, -26, -6, -10, 25, 11, -10, -3, 27
DATA -7, 5, -32, 15, -13, 8, -46, -40, 19, -31, -32, -60, -35, -51, 17, 25
DATA -12, -17, -18, 13, -21, -14, 18, -9, -35, -109, -9, -19, -21, -19, 23, 15
DATA -40, 31, 6, 31, 21, 47, -12, -3, 4, 7, 9, 2, -27, 19, 27, -2
DATA 17, 18, -4, 4, -4, -18, 49, -21, 23, -64, 17, -23, -16, 4, 7, -21
DATA 44, -56, -49, 40, -10, -129, -33, 26, 19, -15, -4, -24, 23, 221, -23, -4
DATA 9, 509, 3, -22, -28, -29, -21, 19, 41, 7, -51, 18, -4, 5, -111, 9
DATA 2951, 2289, 2952, 4066, 3094, 4062, 4809, 4454, 3643, 3267, 3172, 4231, 4499, 3860, 3370, 3980
DATA 4513, 3118, 4052, 5209, 3645, 2596, 4761, 3590
DATA 0, 10, -40, 26, 0, 41, 148, 204, -7, -24, -18, 29, 0, 45, 21, 13
DATA -1, 38, -24, 3, 0, 7, -24, -72, 0, 4, 47, 62, 0, 2, -18, -85
DATA 0, 13, 75, 94, 0, -21, -82, -57, -27, 2, 2, -10, 0, -6, 33, -10
DATA 0, -13, 48, 18, 0, 51, -33, 14, -43, 14, 1, 8, 1, -54, -49, -58
DATA 0, 44, 13, 13, 19, -18, -24, 3, 0, 3, 42, 99, -8, -21, 43, -12
DATA 0, 50, -16, 11, 0, -139, -50, 14, 0, 1, 43, 65, 0, -3, -39, -25
DATA 1001, 150, 704, 160