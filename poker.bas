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

DIM profIn(9), profH(19), profCand(19), profTau(19), oppState(3)
DIM profWin(19, 9), profWrec(19, 19), profBgate(19)
DIM profWtau(19, 9), profBtau(19)
DIM profWout(3, 19), profBout(3)

DIM vpipNum AS FLOAT, vpipDen AS FLOAT
DIM pfrNum AS FLOAT, pfrDen AS FLOAT
DIM foldNum AS FLOAT, foldDen AS FLOAT

DIM memIn(11), memH(19), memCand(19), memTau(19), memState(3)
DIM memWin(19, 11), memWrec(19, 19), memBgate(19)
DIM memWtau(19, 11), memBtau(19)
DIM memWout(3, 19), memBout(3)

DIM brainIn(17), brainH(27), brainCand(27), brainTau(27), brainState(5)
DIM brainWin(27, 17), brainWrec(27, 27), brainBgate(27)
DIM brainWtau(27, 17), brainBtau(27)
DIM brainWout(5, 27), brainBout(5)

DIM pfKanLut(3, 8), pfTactIn(9), pfCtxIn(10), pfH1(47), pfH2(23), pfOut(3)
DIM pfWT1(47, 9), pfBT1(47)
DIM pfWF(47, 10), pfBF(47)
DIM pfWT2(23, 47), pfBT2(23)
DIM pfWO(3, 23), pfBO(3)

DIM kanLut(4, 8), postTactIn(15), postCtxIn(13)
DIM postH1(47), postH2(23), postOut(3)
DIM postWT1(47, 15), postBT1(47)
DIM postWF(47, 13), postBF(47)
DIM postWT2(23, 47), postBT2(23)
DIM postWO(3, 23), postBO(3)

DIM momentum AS FLOAT
DIM styleShock, memShock, aiBarrels, pBarrels, prevWetInt, wetInt, wetDelta, isNewHandFlag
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
  FOR wi = 0 TO 9 : FOR wj = 0 TO 19 : READ profWin(wj, wi) : NEXT wj : NEXT wi
  FOR wi = 0 TO 19 : FOR wj = 0 TO 19 : READ profWrec(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ profBgate(wj) : NEXT wj
  FOR wi = 0 TO 9 : FOR wj = 0 TO 19 : READ profWtau(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ profBtau(wj) : NEXT wj
  FOR wi = 0 TO 19 : FOR wj = 0 TO 3 : READ profWout(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ profBout(wj) : NEXT wj

  RESTORE MemoryNNData
  FOR wi = 0 TO 11 : FOR wj = 0 TO 19 : READ memWin(wj, wi) : NEXT wj : NEXT wi
  FOR wi = 0 TO 19 : FOR wj = 0 TO 19 : READ memWrec(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ memBgate(wj) : NEXT wj
  FOR wi = 0 TO 11 : FOR wj = 0 TO 19 : READ memWtau(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ memBtau(wj) : NEXT wj
  FOR wi = 0 TO 19 : FOR wj = 0 TO 3 : READ memWout(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ memBout(wj) : NEXT wj

  RESTORE BrainNNData
  FOR wi = 0 TO 17 : FOR wj = 0 TO 27 : READ brainWin(wj, wi) : NEXT wj : NEXT wi
  FOR wi = 0 TO 27 : FOR wj = 0 TO 27 : READ brainWrec(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 27 : READ brainBgate(wj) : NEXT wj
  FOR wi = 0 TO 17 : FOR wj = 0 TO 27 : READ brainWtau(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 27 : READ brainBtau(wj) : NEXT wj
  FOR wi = 0 TO 27 : FOR wj = 0 TO 5 : READ brainWout(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 5 : READ brainBout(wj) : NEXT wj

  RESTORE PreflopNNData
  FOR wi = 0 TO 3 : FOR wj = 0 TO 8 : READ pfKanLut(wi, wj) : NEXT wj : NEXT wi
  FOR wi = 0 TO 9 : FOR wj = 0 TO 47 : READ pfWT1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ pfBT1(wj) : NEXT wj
  FOR wi = 0 TO 10 : FOR wj = 0 TO 47 : READ pfWF(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ pfBF(wj) : NEXT wj
  FOR wi = 0 TO 47 : FOR wj = 0 TO 23 : READ pfWT2(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 23 : READ pfBT2(wj) : NEXT wj
  FOR wi = 0 TO 23 : FOR wj = 0 TO 3 : READ pfWO(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ pfBO(wj) : NEXT wj

  RESTORE PostflopNNData
  FOR wi = 0 TO 4 : FOR wj = 0 TO 8 : READ kanLut(wi, wj) : NEXT wj : NEXT wi
  FOR wi = 0 TO 15 : FOR wj = 0 TO 47 : READ postWT1(wj, wi) : NEXT wj : NEXT wi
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
      IF b3 = p0 OR b3 = p1 THEN
        idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
        b3 = remDeck(idx3)
        IF b3 = p0 OR b3 = p1 THEN
          idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
          b3 = remDeck(idx3)
        ENDIF
      ENDIF

      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx4 = (mcSeed >> 8) MOD remCnt
      b4 = remDeck(idx4)
      IF b4 = p0 OR b4 = p1 OR b4 = b3 THEN
        idx4 = idx4 + 1 : IF idx4 >= remCnt THEN idx4 = 0
        b4 = remDeck(idx4)
        IF b4 = p0 OR b4 = p1 OR b4 = b3 THEN
          idx4 = idx4 + 1 : IF idx4 >= remCnt THEN idx4 = 0
          b4 = remDeck(idx4)
          IF b4 = p0 OR b4 = p1 OR b4 = b3 THEN
            idx4 = idx4 + 1 : IF idx4 >= remCnt THEN idx4 = 0
            b4 = remDeck(idx4)
          ENDIF
        ENDIF
      ENDIF
    ELSEIF boardCnt = 4 THEN
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx3 = (mcSeed >> 8) MOD remCnt
      b4 = remDeck(idx3)
      IF b4 = p0 OR b4 = p1 THEN
        idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
        b4 = remDeck(idx3)
        IF b4 = p0 OR b4 = p1 THEN
          idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
          b4 = remDeck(idx3)
        ENDIF
      ENDIF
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
  IF v > NN_SCALE THEN v = NN_SCALE
  IF v >= NN_SCALE THEN
    EvalKAN = kanLut(featIdx, 8)
  ELSE
    idx = v >> 4
    rem = v AND 15
    y0 = kanLut(featIdx, idx)
    y1 = kanLut(featIdx, idx + 1)
    EvalKAN = y0 + ((y1 - y0) * rem) \ 16
  ENDIF
END FUNCTION

FUNCTION EvalPfKAN(featIdx, rawVal)
  LOCAL v, idx, rem, y0, y1
  v = rawVal
  IF v < 0 THEN v = 0
  IF v > NN_SCALE THEN v = NN_SCALE
  IF v >= NN_SCALE THEN
    EvalPfKAN = pfKanLut(featIdx, 8)
  ELSE
    idx = v >> 4
    rem = v AND 15
    y0 = pfKanLut(featIdx, idx)
    y1 = pfKanLut(featIdx, idx + 1)
    EvalPfKAN = y0 + ((y1 - y0) * rem) \ 16
  ENDIF
END FUNCTION

SUB UpdateProfiler(actTypeInt, betToPotInt, facedBetInt, sdStrInt)
  LOCAL wi, wj, acc, zt, tau, isAggrInt, wObsInt
  LOCAL vpipB AS FLOAT, pfrB AS FLOAT, foldB AS FLOAT, totalObs AS FLOAT, bayesUnc AS FLOAT
  LOCAL expAggr AS FLOAT, surprise AS FLOAT, betNorm AS FLOAT, wObsF AS FLOAT

  IF actTypeInt >= 80 THEN isAggrInt = NN_SCALE ELSE isAggrInt = 0
  betNorm = (betToPotInt * 2.0) / NN_SCALE

  IF vpipDen > 12.0 THEN vpipNum = vpipNum * 0.875 : vpipDen = vpipDen * 0.875
  IF pfrDen > 12.0 THEN pfrNum = pfrNum * 0.875 : pfrDen = pfrDen * 0.875
  IF foldDen > 12.0 THEN foldNum = foldNum * 0.875 : foldDen = foldDen * 0.875

  IF sdStrInt > 0 THEN
    IF pBarrels > 0 OR pfAggressor = 0 THEN
      IF sdStrInt < 32 THEN
        pfrNum = MIN(pfrDen, pfrNum + 0.6)
        surprise = ABS(1.0 - (pfrNum / pfrDen)) * 0.75
      ELSEIF sdStrInt > 80 THEN
        pfrNum = MAX(0.1, pfrNum - 0.3)
        surprise = 0.10
      ELSE
        surprise = 0.10
      ENDIF
    ELSE
      IF sdStrInt > 90 THEN
        vpipNum = MAX(0.2, vpipNum - 0.4)
        surprise = ABS(1.0 - (vpipNum / vpipDen)) * 0.65
      ELSEIF sdStrInt < 60 THEN
        vpipNum = MIN(vpipDen, vpipNum + 0.3)
        surprise = 0.10
      ELSE
        surprise = 0.10
      ENDIF
    ENDIF
  ELSE
    IF street = 0 THEN
      vpipDen = vpipDen + 1.0
      IF actTypeInt > 12 THEN vpipNum = vpipNum + 1.0
      pfrDen = pfrDen + 1.0
      IF isAggrInt > 64 THEN pfrNum = pfrNum + 1.0
    ENDIF

    IF facedBetInt > 0 THEN
      IF actTypeInt < 12 THEN
        wObsInt = MIN(176, MAX(80, 192 - facedBetInt))
        wObsF = wObsInt / 128.0
        foldDen = foldDen + wObsF
        foldNum = foldNum + wObsF
      ELSE
        wObsInt = MIN(176, MAX(80, 64 + facedBetInt))
        wObsF = wObsInt / 128.0
        foldDen = foldDen + wObsF
      ENDIF
    ENDIF

    expAggr = 0.5 * (vpipNum / vpipDen) + 0.5 * (pfrNum / pfrDen)
    IF actTypeInt < 12 THEN
      surprise = ABS(1.0 - (foldNum / foldDen))
    ELSEIF isAggrInt > 64 THEN
      surprise = ABS(1.0 - expAggr)
      IF betNorm > 1.3 THEN surprise = surprise + 0.25
    ELSE
      surprise = ABS(0.5 - (vpipNum / vpipDen)) * 0.5
    ENDIF
  ENDIF

  IF surprise > 1.0 THEN surprise = 1.0

  vpipB = vpipNum / vpipDen
  pfrB = pfrNum / pfrDen
  foldB = foldNum / foldDen
  totalObs = (vpipDen - 3.0) + (foldDen - 3.0)
  IF totalObs < 0.0 THEN totalObs = 0.0
  bayesUnc = 3.0 / (totalObs + 3.0)

  profIn(0) = actTypeInt
  profIn(1) = betToPotInt
  profIn(2) = (street * NN_SCALE) \ 3
  profIn(3) = isAggrInt
  profIn(4) = INT(vpipB * NN_SCALE)
  profIn(5) = INT(pfrB * NN_SCALE)
  profIn(6) = INT(foldB * NN_SCALE)
  profIn(7) = INT(bayesUnc * NN_SCALE)
  profIn(8) = INT(surprise * NN_SCALE)
  profIn(9) = sdStrInt

  FOR wj = 0 TO 19
    acc = profBgate(wj)
    FOR wi = 0 TO 9
      acc = acc + profIn(wi) * profWin(wj, wi)
    NEXT wi
    FOR wi = 0 TO 19
      acc = acc + profH(wi) * profWrec(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    profCand(wj) = acc

    zt = profBtau(wj)
    FOR wi = 0 TO 9
      zt = zt + profIn(wi) * profWtau(wj, wi)
    NEXT wi
    tau = FloorDiv(zt, NN_SCALE) + (NN_SCALE \ 2)
    IF tau < 16 THEN tau = 16
    IF tau > NN_SCALE THEN tau = NN_SCALE
    profTau(wj) = tau
  NEXT wj

  FOR wj = 0 TO 19
    profH(wj) = FloorDiv(profH(wj) * (NN_SCALE - profTau(wj)) + profCand(wj) * profTau(wj), NN_SCALE)
  NEXT wj

  FOR wj = 0 TO 3
    acc = profBout(wj)
    FOR wi = 0 TO 19
      acc = acc + profH(wi) * profWout(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    oppState(wj) = acc
  NEXT wj
END SUB
SUB UpdateMemory(actorInt, actTypeInt, betNormInt, sdBluffInt, sdNutsInt)
  LOCAL wi, wj, acc, zt, tau, potNormInt, raisesNormInt, inPosInt
  potNormInt = MIN(NN_SCALE, (pot * NN_SCALE) \ MAX(1, bbCur * 15))
  raisesNormInt = MIN(NN_SCALE, (streetRaises * NN_SCALE) \ 3)
  IF dealer = 1 THEN inPosInt = NN_SCALE ELSE inPosInt = 0

  memIn(0) = actorInt
  memIn(1) = actTypeInt
  memIn(2) = betNormInt
  memIn(3) = (street * NN_SCALE) \ 3
  memIn(4) = wetInt
  memIn(5) = potNormInt
  memIn(6) = raisesNormInt
  memIn(7) = inPosInt
  memIn(8) = isNewHandFlag
  memIn(9) = sdBluffInt
  memIn(10) = sdNutsInt
  memIn(11) = wetDelta

  FOR wj = 0 TO 19
    acc = memBgate(wj)
    FOR wi = 0 TO 11
      acc = acc + memIn(wi) * memWin(wj, wi)
    NEXT wi
    FOR wi = 0 TO 19
      acc = acc + memH(wi) * memWrec(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memCand(wj) = acc

    zt = memBtau(wj)
    FOR wi = 0 TO 11
      zt = zt + memIn(wi) * memWtau(wj, wi)
    NEXT wi
    tau = FloorDiv(zt, NN_SCALE) + (NN_SCALE \ 2)
    IF tau < 16 THEN tau = 16
    IF tau > NN_SCALE THEN tau = NN_SCALE
    memTau(wj) = tau
  NEXT wj

  FOR wj = 0 TO 19
    memH(wj) = FloorDiv(memH(wj) * (NN_SCALE - memTau(wj)) + memCand(wj) * memTau(wj), NN_SCALE)
  NEXT wj

  FOR wj = 0 TO 3
    acc = memBout(wj)
    FOR wi = 0 TO 19
      acc = acc + memH(wi) * memWout(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memState(wj) = acc
  NEXT wj

  isNewHandFlag = 0
  wetDelta = 0
END SUB

SUB UpdateBrain
  LOCAL wi, wj, acc, zt, tau, fStyleShock, fMemShock, toCall, effStack, bbLeftInt, poInt, momInt
  IF styleShock < 35 THEN fStyleShock = 0 ELSE fStyleShock = styleShock
  IF memShock < 35 THEN fMemShock = 0 ELSE fMemShock = memShock

  toCall = pBet - aiBet
  IF toCall < 0 THEN toCall = 0
  effStack = MIN(aiStack, pStack + toCall)
  bbLeftInt = MIN(NN_SCALE, (effStack * NN_SCALE) \ MAX(1, bbCur * 25))
  IF pot + toCall > 0 THEN poInt = (toCall * NN_SCALE) \ (pot + toCall) ELSE poInt = 0
  momInt = INT(momentum * NN_SCALE)

  brainIn(0) = oppState(0)
  brainIn(1) = oppState(1)
  brainIn(2) = oppState(2)
  brainIn(3) = oppState(3)
  brainIn(4) = memState(0)
  brainIn(5) = memState(1)
  brainIn(6) = memState(2)
  brainIn(7) = memState(3)
  brainIn(8) = bbLeftInt
  brainIn(9) = poInt
  brainIn(10) = (street * NN_SCALE) \ 3
  brainIn(11) = momInt
  brainIn(12) = fStyleShock
  brainIn(13) = fMemShock
  brainIn(14) = (fStyleShock * 8) \ 10
  brainIn(15) = (fStyleShock * 7) \ 10
  brainIn(16) = (fMemShock * 8) \ 10
  brainIn(17) = (fMemShock * 9) \ 10

  FOR wj = 0 TO 27
    acc = brainBgate(wj)
    FOR wi = 0 TO 17
      acc = acc + brainIn(wi) * brainWin(wj, wi)
    NEXT wi
    FOR wi = 0 TO 27
      acc = acc + brainH(wi) * brainWrec(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainCand(wj) = acc

    zt = brainBtau(wj)
    FOR wi = 0 TO 17
      zt = zt + brainIn(wi) * brainWtau(wj, wi)
    NEXT wi
    tau = FloorDiv(zt, NN_SCALE) + (NN_SCALE \ 2)
    IF tau < 16 THEN tau = 16
    IF tau > NN_SCALE THEN tau = NN_SCALE
    brainTau(wj) = tau
  NEXT wj

  FOR wj = 0 TO 27
    brainH(wj) = FloorDiv(brainH(wj) * (NN_SCALE - brainTau(wj)) + brainCand(wj) * brainTau(wj), NN_SCALE)
  NEXT wj

  FOR wj = 0 TO 5
    acc = brainBout(wj)
    FOR wi = 0 TO 27
      acc = acc + brainH(wi) * brainWout(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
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
    pfTactIn(0) = EvalPfKAN(0, eqInt)
    IF dealer = 1 THEN pfTactIn(1) = NN_SCALE ELSE pfTactIn(1) = 0
    pfTactIn(2) = EvalPfKAN(1, bbLeftInt)
    pfTactIn(3) = EvalPfKAN(2, poInt)
    pfTactIn(4) = EvalPfKAN(3, (MIN(streetRaises, 3) * NN_SCALE) \ 3)
    pfTactIn(5) = momInt
    pfTactIn(6) = oppState(2)
    pfTactIn(7) = brainState(2)
    pfTactIn(8) = brainState(4)
    pfTactIn(9) = brainState(5)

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

    FOR wj = 0 TO 47
      acc = pfBT1(wj)
      FOR wi = 0 TO 9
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

    FOR wj = 0 TO 23
      acc = pfBT2(wj)
      FOR wi = 0 TO 47
        acc = acc + pfH1(wi) * pfWT2(wj, wi)
      NEXT wi
      acc = FloorDiv(acc, NN_SCALE)
      IF acc < 0 THEN acc = 0
      IF acc > NN_SCALE THEN acc = NN_SCALE
      pfH2(wj) = acc
    NEXT wj

    FOR wj = 0 TO 3
      acc = pfBO(wj)
      FOR wi = 0 TO 23
        acc = acc + pfH2(wi) * pfWO(wj, wi)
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
  postTactIn(11) = oppState(1)
  postTactIn(12) = oppState(2)
  postTactIn(13) = memState(2)
  postTactIn(14) = brainState(2)
  postTactIn(15) = brainState(5)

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
    FOR wi = 0 TO 15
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
      IF eqInt < 82 AND wetInt < 55 THEN
        sizeMult = sizeMult - (brainState(5) / 128.0) * 0.15
      ENDIF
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
  LOCAL facedInt, btpInt, betNormInt, actCodeInt
  IF pStack = 0 THEN EXIT SUB
  callVal = aiBet - pBet
  IF callVal < 0 THEN callVal = 0
  IF callVal > pStack THEN callVal = pStack

  IF callVal > 0 THEN
    facedInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
  ELSE
    facedInt = 0
  ENDIF
  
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
        UpdateProfiler 0, 0, facedInt, 0
        UpdateMemory 0, 0, 0, 0, 0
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
          UpdateProfiler 32, 0, 0, 0
          UpdateMemory 0, 42, 0, 0, 0
          UpdateBrain
        ELSE
          btpInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
          betNormInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot * 2))
          styleShock = MAX(0, oppState(1) - 83)
          UpdateProfiler 51, btpInt, facedInt, 0
          UpdateMemory 0, 42, betNormInt, 0, 0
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
        betNormInt = MIN(NN_SCALE, (addVal * NN_SCALE) \ MAX(1, pot * 2))
        IF betNormInt >= 74 THEN actCodeInt = NN_SCALE ELSE actCodeInt = 96

        styleShock = MIN(NN_SCALE, MAX(0, ((oppState(0) - 58) * 14) \ 10 + ((64 - oppState(1)) * 6) \ 10))
        IF memState(1) > 80 OR memState(2) < 60 OR betNormInt > 74 THEN
          memShock = MAX(memShock, MIN(NN_SCALE, 70 + (betNormInt \ 2)))
        ENDIF
        UpdateProfiler actCodeInt, btpInt, facedInt, 0
        UpdateMemory 0, actCodeInt, betNormInt, 0, 0
        UpdateBrain
        pStack = pStack - addVal
        pBet = pBet + addVal
        pot = pot + addVal
        raiseStep = MAX(raiseStep, pBet - aiBet)
        minRaiseTo = pBet + raiseStep
        streetRaises = streetRaises + 1
        pBarrels = pBarrels + 1
        IF street = 0 THEN pfAggressor = 0
        PlaySfx 1
        AddLog "PLAYER raises to $" + STR$(pBet) + "."
        EXIT SUB
      ENDIF
    ENDIF
  LOOP
END SUB

SUB AITurn(finFlag)
  LOCAL callVal, maxAiAdd, betNormInt, actCodeInt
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
    UpdateMemory NN_SCALE, 0, 0, 0, 0
    PlaySfx 3
    AddLog "AI_BOT folds."
    pStack = pStack + pot
    pot = 0
    finFlag = 2
  ELSEIF aiActOut = 2 AND aiRaiseAmt > callVal AND maxAiAdd > callVal THEN
    IF aiRaiseAmt > maxAiAdd THEN aiRaiseAmt = maxAiAdd
    betNormInt = MIN(NN_SCALE, (aiRaiseAmt * NN_SCALE) \ MAX(1, pot * 2))
    IF betNormInt >= 74 THEN actCodeInt = NN_SCALE ELSE actCodeInt = 96
    aiStack = aiStack - aiRaiseAmt
    aiBet = aiBet + aiRaiseAmt
    pot = pot + aiRaiseAmt
    raiseStep = MAX(raiseStep, aiBet - pBet)
    minRaiseTo = aiBet + raiseStep
    streetRaises = streetRaises + 1
    aiBarrels = aiBarrels + 1
    UpdateMemory NN_SCALE, actCodeInt, betNormInt, 0, 0
    IF street = 0 THEN pfAggressor = 1
    PlaySfx 1
    AddLog "AI_BOT raises to $" + STR$(aiBet) + "."
  ELSE
    betNormInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot * 2))
    UpdateMemory NN_SCALE, 42, betNormInt, 0, 0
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
  LOCAL stFlag, bi, newC, startAiStack, sdStrInt, aiStrInt, sdBluffInt, sdNutsInt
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
  aiBarrels = 0
  pBarrels = 0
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

  sdStrInt = MIN(NN_SCALE, MAX(1, INT(scoreP / 55000.0)))
  aiStrInt = MIN(NN_SCALE, INT(scoreAi / 55000.0))
  UpdateProfiler 64, 0, 0, sdStrInt

  IF pBarrels >= 2 THEN
    sdBluffInt = 0 : sdNutsInt = 0
    IF sdStrInt < 35 THEN sdBluffInt = NN_SCALE
    IF sdStrInt > 65 THEN sdNutsInt = NN_SCALE
    UpdateMemory 0, 96, 64, sdBluffInt, sdNutsInt
  ENDIF

  sdBluffInt = 0 : sdNutsInt = 0
  IF aiBarrels >= 2 AND aiStrInt < 35 AND scoreP > scoreAi THEN
    sdBluffInt = NN_SCALE
  ELSEIF aiBarrels >= 2 AND aiStrInt > 65 THEN
    sdNutsInt = NN_SCALE
  ENDIF
  UpdateMemory NN_SCALE, 96, 64, sdBluffInt, sdNutsInt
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

  MATH SET 0, profH()
  MATH SET 0, memH()
  MATH SET 0, brainH()

  vpipNum = 1.5 : vpipDen = 3.0
  pfrNum = 0.8  : pfrDen = 3.0
  foldNum = 1.5 : foldDen = 3.0

  oppState(0) = 64
  oppState(1) = 45
  oppState(2) = 58
  oppState(3) = 122
  memState(0) = 19
  memState(1) = 64
  memState(2) = 102
  memState(3) = 64
  brainState(0) = 90
  brainState(1) = 109
  brainState(2) = 50
  brainState(3) = 64
  brainState(4) = 64
  brainState(5) = 80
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
DATA 47, 14, 14, 0, 3, 0, 36, 23, 3, -56, 27, -4, -68, -21, -6, -6, 28, 63, -37, -22, 29, 16, 1, -8, 69, -18, -35, 6, 7, -7, -8, -4, -8, 68, -31, 23, -6, -25, 48, 4, -28, -15, 4, 2, 34, -7
DATA 10, -3, -12, 29, -12, 12, 7, -50, 20, -4, 16, 14, -156, -2, -40, -62, 31, -13, -28, 19, 4, -38, 48, 40, 9, 27, 32, -24, 6, -8, -14, -58, 47, -41, 24, -3, 16, 9, 17, 5, 32, 9, 10, 9, -5
DATA -41, 5, 6, 36, 11, -6, -11, 14, 2, 13, -15, -17, -46, 28, 18, 21, -6, -29, -20, 40, 35, -67, -1, 6, 17, 37, 33, -9, -17, -2, -21, 2, 93, -35, 25, -12, 54, -7, 54, -27, -74, 40, -3, 15
DATA 4, 50, -54, -22, 37, 53, 59, 5, -31, -17, -42, 75, 99, -30, 73, -21, 24, 41, -22, -57, -48, -75, 12, -83, 13, 55, 16, -9, -36, -71, -12, 62, 20, 17, -12, 92, 7, -6, 7, 31, 2, 41, 36
DATA -134, 13, 13, -87, 109, -19, 10, 3, -24, 52, -25, -479, -47, -64, 17, 93, -3, 10, -46, -31, -41, 1
DATA 29, 40, -20, 20, -78, -3, -45, 45, -33, 14, 38, 25, 13, -29, 8, 53, 65, -34, -16, 16, -14, -13, -54, -22, 10, -6, -50, 35, -49, -11, 39, -26, 4, 10, -25, 0, 42, 30, -25, -13, 5, -35, 5
DATA -218, -20, 48, -5, -24, -47, 4, -16, -3, 19, -45, 13, -31, -15, -15, -23, 5, -5, -15, -71, 35, -20, -2, -10, 11, -15, -3, -28, -13, 25, -16, 12, -30, -7, 28, -66, 4, 23, -1, 86, 64, 60
DATA -6, -73, -10, -8, -24, -126, -12, -27, 35, -46, -34, -10, 0, 47, -12, -3, 24, -23, 19, -14, -15, 6, 3, 41, 21, 52, 35, -7, -6, 8, -7, -13, -27, -23, 22, -12, 14, 28, 32, 8, 9, -24, -26
DATA -6, -5, 30, 37, -3, -33, 11, -22, 14, 32, 0, 3, 0, 14, -69, -18, -19, 20, -19, 5, 36, 0, 22, -70, -3, 89, 10, 48, 32, -41, -54, 41, 8, 24, 22, -141, -42, 10, 31, -39, 21, -24, 257, 46
DATA -20, -236, 9, 4, -46, -3, 4, 26, -10, -28, -14, 17, -18, -68, 1, -38, -4, -10, -35, -53, -2, 28, 10, 4, -17, -34, -52, 39, 10, 6, 16, -22, 4, 72, 12, -3, 16, -8, 53, 19, -20, -69, -3
DATA 48, 19, -3, -29, -11, -21, -72, 64, -17, -54, -11, 10, 7, -62, -24, 34, -31, -39, 40, -5, -9, 15, -17, -51, 21, -27, -5, -34, 72, -11, -20, 18, 1, 4, -19, -91, 62, 43, -42, 8, 13, -52
DATA 32, -54, 41, -18, -15, -100, 114, -27, -43, -45, 46, 39, 40, 27, -61, 68, 40, 24, 102, -116, 97, -39, 14, -3, -22, 25, -19, -1, 27, 10, -9, 36, -24, 53, 47, -47, 43, -1, -12, 9, 21, 13
DATA 6, -12, 11, -26, -96, -24, 39, -17, 17, -22, 23, 80, -67, 2, 18, -15, 26, 23, -20, 33, 20, 6, 52, -75, 12, -26, -12, 20, 1, -139, -17, 82, 18, -76, 10, -15, 3, 17, -15, -35, -20, 43, 20
DATA -19, 9, 57, 77, 69, -30, 9, -86, 126, 34, 75, 31, -14, -126, -21, -8, 33, -72, -48, -46, 43, -58, 10, 13, 37, -40, 15, 58, 47, 0, 46, 45, 72, 25, -55, 4, 18, -5, -4, 31, 19, -12, -36
DATA -3, -14, -1, 35, 8, 49, 81, 30, 3, -18, 6, -50, -49, -32, 17
DATA -6336, 1829, 2329, 4370, 6904, -2326, 1578, -996, -3567, 423, -1592, -375, 476, -2001, -881, -2540, -1700, -416, 4318, -3045
DATA 22, -30, -16, 11, -102, 42, 13, -12, 94, 61, 114, -2, 467, 44, -122, -20, 6, 97, 20, 28, -16, -33, 4, 68, -6, -12, 11, 26, 13, -39, 127, 47, 363, -83, -273, -2, -9, -61, 34, -18, 58, 14
DATA 27, -11, 9, -146, -2, -3, -86, 29, -48, -46, -76, 81, -16, 77, -15, 28, -57, 15, 27, -47, -20, -21, -188, -32, -20, 14, 34, -4, -48, 26, 290, 62, -250, 44, -139, -28, 87, -93, -41, -20
DATA 9, 5, 24, 68, -28, -3, 64, 0, 24, -9, 6, -141, 38, -85, 42, -46, -46, -14, -135, -20, 21, -106, -40, -29, 8, -77, 43, -72, -30, -18, -64, -115, -77, 39, -10, -101, -17, 9, 28, -43, 19
DATA -2, -24, 66, -7, -19, 33, -48, 23, 52, -176, 18, 93, 23, 15, -15, -58, -72, 37, 82, -68, -63, 29, -48, 13, 345, -46, 21, -69, -56, 67, -119, -136, 128, -65, 15, -44, -22, 47, -114, 4
DATA 128, -110, 79, 38, 28, 38, 19, 9, -59, 191, 89, -27, -44, 27, 24, -54, 75, 40, 27, -124, -582, 34, 139, 9, -191, 25, -73, 98, 91, 349, 237, 131, 206, 91, 30, -93, -174
DATA -2952, 1233, 3995, 1237, 2995, 4063, 2069, 760, 1973, -2621, -56, -2186, -10634, -12433, 779, -2524, -2856, -4106, -9144, 2254
DATA 3, -17, 16, 25, 17, 10, 1, 0, -21, -5, -11, -9, 34, -4, 25, -16, 18, -9, 4, 8, 13, 15, 18, -5, 26, 5, 16, 42, 21, 25, 42, 61, -30, 9, -27, 4, 10, -36, 0, 38, -11, 52, 0, -1, -9, 23, -20
DATA 8, 52, -38, 35, 5, 51, -8, -15, -10, -8, -4, -5, -31, 7, -20, 21, -20, -12, 20, 9, -29, -36, 35, -52, -8, 9, -34, 4, 2, -17, 32, 35, -28
DATA 4666, 3288, 2896, 1621

MemoryNNData:
DATA -12, -5, 27, -27, 42, -63, -46, 27, 46, 21, -185, -34, -23, 62, 32, -2, 27, 28, -10, 0, 13, 27, 52, 0, 30, -40, 46, -10, 2, 10, -53, -51, 30, 22, -5, 1, -26, 19, 11, 14, 16, 22, 33, 6
DATA 34, -71, 23, 19, 20, -9, 74, 22, 17, 3, -10, 23, -95, 16, 9, 6, -49, 9, -24, -36, 10, 61, -14, 6, -24, -59, 18, 13, -64, -2, 23, 22, 34, 32, -18, 3, 21, -7, 15, -14, -38, -4, 12, 4, 2
DATA -16, -4, 35, -19, -3, 13, 37, 23, 3, -19, -13, 40, -55, -12, 2, 8, -23, 13, 10, -2, 15, 48, 37, -39, -2, -14, 2, -47, -23, 6, 11, -22, -1, 71, 16, 51, -88, 52, 54, 1, 21, 18, 42, -20, 6
DATA 22, 23, -34, 35, -16, 15, -13, -22, 2, 52, 36, -2, -10, 0, -22, -41, -111, 19, -16, 14, -21, 50, 7, -50, 23, 6, -2, 107, 2, -15, -8, 27, -9, -65, -30, 26, 37, -6, 49, 23, 77, 44, -6
DATA -34, -26, 23, -12, -35, 3, 49, 63, -68, -10, 17, 35, -26, -26, -23, -6, -13, 41, 38, -20, -30, 48, 82, -2, -87, 9, -30, -50, 85, 2, -6, -131, 69, -212, 66, 67, 23, -99, 8, 75, -7, -36
DATA -149, -31, -2, 31, -20, -19, 16, -16, -10, 13, -21, -101, 3, -45, 6, -18, 40, -13, -20, -14, 31
DATA 3, -32, -29, 22, 28, -55, 46, 5, -20, -8, -7, -34, -21, 8, 44, 7, -83, 10, 36, -27, 10, 8, -1, 7, 24, 13, -4, 11, 4, -29, -4, -33, -15, 2, 30, 30, 7, 9, -13, -5, -7, 10, 4, 4, 69, -11
DATA -53, 38, -5, 8, 2, 23, -23, 30, -21, -10, -13, 12, 15, 29, 37, 1, -7, 18, 47, -38, -11, 2, 52, 82, 57, 24, 56, 10, 1, -14, -5, -35, 25, 2, -28, 22, 9, 28, -4, -21, -22, 13, 6, -44, 23
DATA 31, 6, -40, -37, 9, 20, 3, 9, -1, -10, 42, 9, -65, -15, 3, -72, -17, -46, 17, -54, 21, -30, 22, -13, -10, -16, -9, -26, 36, 10, -77, 3, -31, -53, 13, 28, -21, -38, 11, 7, 6, -9, 22, 26
DATA 21, 2, -32, -20, -5, -22, 25, 6, 4, 16, 2, -3, 13, 32, 23, 13, -10, -15, -3, -17, -1, -2, 8, 10, 2, -43, 15, 0, 47, 64, -2, 10, -6, 51, -20, -4, 9, -29, 8, -4, 5, -11, 24, 58, 42, -7
DATA -4, -4, -17, 13, 14, 18, 11, -22, 49, 4, 20, -9, 18, -22, 28, -9, 21, -9, -54, 26, -8, -2, -1, -24, -6, -15, 24, 34, -8, 175, -60, 32, -6, 14, -23, 5, 36, -33, -6, -12, 20, 32, -24, -11
DATA 37, 16, -23, 59, -65, -16, -11, -56, -6, 21, 10, -21, 1, -13, 13, -6, 12, -12, 50, 18, 9, 20, -2, -34, -8, 111, -69, 29, -21, -4, 24, 58, -43, 64, -39, 12, 115, 0, 14, 3, 49, 11, -58
DATA -18, 29, -58, 15, -36, -18, -15, 5, -2, -2, 15, -22, 22, 21, -4, -68, -49, -1, 6, 29, 13, -62, -30, 8, -17, -24, -49, 16, 3, -32, -16, -1, -64, 18, -15, 20, -20, -10, -8, 7, 8, 28, -13
DATA -54, 24, -22, -7, 21, 9, 2, -33, 30, 49, 31, 13, -4, -45, -9, -7, -45, -8, 39, 35, -35, 49, -24, -37, 32, 25, -32, -12, -50, -29, 0, -7, -42, -40, -20, 4, -3, -11, 11, 37, -11, 41, -33
DATA -41, 14, 30, 25, -51, -14, -43, -2, 4, 23, -49, 70, 29, 8, -101, -39, 10, 10, -15, 20, 100, -41, -22, 171, 13, 8, -38, 15, 0, -17, -12, 22, 10, -9, 38, -64, 15, -15, -33, 2, 17, 14, -19
DATA 17, -18, 30
DATA -1488, 3960, -5874, -2402, -3496, 6626, 1622, 83, 3511, 423, -2079, -2812, 1474, -1405, 1450, 6291, 6066, -1348, -3200, 129
DATA 114, 78, 249, -59, -48, -125, -26, 135, 51, -2, -201, 28, 108, -7, 57, -59, 42, 30, -51, 427, 81, 299, -80, 362, 35, 42, 186, 65, 24, -9, -15, -31, -67, 58, 35, 38, 8, 233, 14, 23, 24
DATA -12, -25, 355, 6, 11, 110, 16, 38, 79, 266, -48, 30, 65, 101, 87, 27, 154, 134, 51, -8, -102, -122, -108, -26, -42, -129, -62, -46, -109, -195, -15, -72, 3, -1, -6, -31, 44, -25, -111
DATA 14, -7, 10, -74, 7, 2, -6, -39, -43, -76, -247, -60, 8, 11, 26, -11, -14, 6, -21, 2, 103, -28, -109, 205, -9, 10, -8, -63, -63, -87, -128, -20, -81, 31, 15, 53, -43, 36, 62, -8, 29, -89
DATA 114, 506, 49, -43, -35, 33, 45, 214, -189, 28, 12, 113, 92, -30, -6, 168, 35, 7, -61, 39, -3, -110, -24, 20, 88, 97, -10, -78, -297, -9, -36, 29, 64, -77, -24, 117, 25, -185, 40, 130
DATA 544, 51, 31, 129, 454, 80, 37, 153, 176, 20, 6, 131, 4, 125, 203, -19, -25, 38, -10, -14, 2, 283, -16, 31, -81, 14, 139, 298, -282, 27, -144, 36, 209, -12, -94, -95, -10, 11, 17, 107
DATA 65, 42, 5, -27, -65, -136, -80, 136, 170, 20, 168, 7, 91, -7, 1, 444, 254, -24, 0, -32, -97, -106, 18, -55, -23, -50, -13, -39, -205, -26, 8, -49, 11, -42, 16, 84, -53, -33
DATA 24650, 4490, 9710, -11998, 1574, 2791, 15938, 8130, -2745, -9224, -13982, -144, -2062, 37, 525, 8264, 4759, 2105, 1353, -6908
DATA -4, -58, -42, -15, -34, 27, 4, 9, 63, 76, -13, -10, -20, -2, -88, -19, 30, 27, -38, -2, -42, 68, 35, 18, 44, -36, 20, 2, 41, 27, 6, 24, -19, -3, -30, 35, -4, -10, 1, -57, -4, 13, -98
DATA -2, 33, -16, -15, -6, 47, 26, -5, -29, -29, 43, 29, -16, -3, -1, 9, 26, 75, 0, 54, 28, -67, -1, -9, -24, 18, -5, -11, -16, 2, -28, 62, -7, 11, -8, 27, 44
DATA 2002, 638, 5585, 3041

BrainNNData:
DATA 14, -1, -31, 0, 1, -11, 6, -12, 66, -10, 11, 41, -6, 2, 37, -86, -37, 7, 8, 114, -12, 9, 20, -45, 36, 22, 45, 36, -56, -15, 43, 16, 4, 29, 67, 15, 19, -5, 3, 29, -57, 8, -30, -33, 11
DATA 21, 49, 37, -21, -27, -17, -12, -18, -2, 1, -9, 2, -3, 11, 15, -9, -7, 32, 0, 8, 12, -20, 15, 11, -6, 15, -35, -46, 19, -15, -7, -49, 50, 5, -32, -12, 72, 21, 39, 34, 32, 6, 26, 28, 4
DATA -51, 69, 27, -61, 10, 16, -54, -3, -62, -97, -1, -16, 26, 12, 38, -9, -11, 17, 6, 4, 6, 35, 1, 4, -44, -23, -3, -10, -6, 1, 36, -30, -1, 26, -7, -5, -38, 51, 16, 8, 36, -18, 7, -10, 23
DATA -1, -10, -11, 20, -27, 25, -20, -55, -19, -1, 10, -5, -10, 20, 19, -8, -36, -39, 5, -81, -78, -26, -14, 2, 10, -38, -55, -9, 42, 18, -26, -14, 26, -7, -35, -17, -2, 8, 18, 19, 3, 28, 12
DATA -14, 29, 35, 1, 30, 21, -2, -49, -1, -12, 12, -13, -7, -22, 22, 10, 12, 35, -11, -2, -93, -19, 2, -6, -34, 13, 39, 26, -20, 1, 20, -2, -24, -5, -22, 5, -33, -2, 16, -29, -3, -20, 15, 15
DATA 1, 45, 1, -8, -1, 77, 22, 2, 5, -2, -1, -32, 16, 34, -10, 124, 60, -46, 7, -10, -33, -8, 42, -11, -2, -10, 15, -17, -39, 53, 0, 5, 29, 0, 1, -3, -5, 0, 15, -26, -3, 5, 16, 0, -8, -29, 3
DATA 6, 0, 4, 1, 3, 1, -38, -3, -2, -2, 35, -17, -23, -55, 0, 47, 0, 0, -24, 59, 8, -1, -1, -27, 0, -5, -12, 6, 0, 0, 0, -14, 8, 0, -1, 0, 0, 0, -3, -2, 0, 109, 1, 330, -5, -3, 3, -8, 22, 4
DATA -1, 32, 0, 35, 62, -21, -4, -2, 0, 40, 4, 2, 46, -6, -4, 3, 5, 11, 208, 141, 36, -104, -18, -5, -23, 21, -13, -39, -62, -21, 8, 12, -107, -45, -11, 0, 19, 128, 0, -32, 46, -8, -14, 23
DATA 23, 74, -24, 16, -22, -19, 57, 7, 9, -9, -10, 18, 32, -10, -3, -4, 32, -8, -9, -28, -16, -37, -50, 52, 15, -11, -6, 1, 5, 62, 192, 169, -4, -105, 18, 44, 5, -49, -6, -36, -35, 0, 6, -14
DATA -174, -2, 3, -23, -9, 86, -70, -24, -14, 0, -68, -6, -34, 41, 228, 126, -55, -99, 41, -26, -11, -37, -17, -47, -47, -11, -16, -17, -111, -60, -5, 32, -33, 107, -34, 55, -50, 49, -25, -8
DATA -4, -66, 39, 16, -2, 6, 48, 5, -14, -34, -8, -3, -19, -33, -44, 13, 18, -23, 28, 33, 32, 13, -56, 16, 4, 16, 31, -21, -3, -25, -19, 11, 25, 23, 8, -11, 3, 27, -52, -26, 18, -1, 41, 28
DATA -17, -44, -1, -9, -14, 35, -70, 34, -25, -1, -14, 15, 18
DATA -10, -2, -25, 6, 23, 50, 28, 44, 3, -12, -67, 30, -7, -9, -3, 1, 6, -22, -8, -10, 7, -36, -21, -2, -4, 37, 1, -3, -8, -90, -15, 2, -69, 0, -4, 4, 43, 49, -8, 24, -6, 1, -129, 44, -47
DATA -13, 2, -1, 25, -37, -1, 3, -3, 12, -1, 55, 21, -349, 24, -1, -82, 3, 27, 4, 44, 12, 11, -51, -3, 1, -69, 57, -78, -4, 6, 8, -3, -23, 1, -14, 5, 3, 1, 81, -27, -18, 9, -11, 23, 1, 19
DATA -14, 9, -1, -20, 28, -25, 5, -44, 14, -5, -14, 6, -1, 4, 3, 2, -18, 5, 15, -4, 16, 29, 54, -160, -12, -55, 25, -5, 0, 24, -160, -5, -8, 56, 1, -75, -88, 79, -16, 25, 2, -69, 53, -9, -17
DATA 31, -12, -38, 31, -28, 20, -12, 7, 18, -12, -2, -3, -8, -29, 12, 16, -20, -9, -17, -99, -18, -35, -5, 17, 46, -61, -2, -11, -29, -19, -15, 32, -60, 29, -6, -8, -100, 16, -32, -18, 15
DATA 22, 24, -5, -13, 6, -27, 14, -39, 9, 2, 7, -14, 18, -3, 21, -5, -10, 2, -4, -16, -333, -75, 3, 13, 18, 5, -10, -23, -42, -140, -8, 126, -2, 26, 14, 40, -41, -17, -5, 14, 3, 9, -97, 9
DATA 24, 19, 59, -30, 0, -32, 32, -8, -5, 18, -13, 14, 28, 22, 2, -17, 14, 3, -28, 20, 8, 17, -5, -17, -14, -6, 0, -1, 9, -6, -7, 0, -6, -3, 30, -37, 22, 24, 13, -23, -28, 27, 23, 25, 13
DATA -32, -10, -37, 4, -10, 33, 4, 15, 8, -4, 16, 23, -25, 7, -11, 3, -13, 2, -101, 2, 6, -16, 6, -12, 21, 5, -21, -1, -21, -27, 1, -11, -9, 28, -17, -19, -11, -18, 4, 13, 25, 16, -43, 24
DATA 34, 25, -126, 22, 32, -36, -2, 11, 11, -5, 7, -8, -48, 3, -20, -14, 4, 17, -26, 20, -5, 8, -13, 2, 16, 11, 11, -34, -9, 1, 13, -17, -4, -39, 7, -1, -10, 18, 17, -3, -12, -35, 1, 8, 25
DATA 9, -8, -29, -29, 19, -9, 8, 14, -24, 18, -5, 20, -39, -13, 12, 3, -7, 42, 0, -12, 13, -22, 51, 11, -6, -52, 9, 23, -11, 11, -24, -2, 16, 3, 18, 42, 32, -4, 10, 12, 33, -6, 0, -8, 10
DATA -11, -14, -16, 44, 3, -12, 30, -24, -17, -4, 15, 18, -40, 30, 16, 0, -2, -2, 3, -1, -34, 6, 15, -13, -46, 1, -10, 6, -14, -5, -7, -24, 33, 31, 44, -11, 10, 36, 12, 18, 4, -3, 53, -16, 4
DATA -14, 9, -25, -3, -19, 1, -17, -4, -26, -14, -8, -8, 30, -14, 13, -20, -28, -4, -7, -6, 29, 6, -26, -20, 34, 25, -23, -5, 25, -32, 28, 2, -15, -9, -5, -39, 49, -8, 29, 24, -39, -14, -12
DATA 0, -7, -20, -6, -7, -14, -8, 1, 0, 26, 20, -40, 4, -24, 10, 59, -13, -42, -14, 3, 7, 3, 18, -19, 19, 17, -26, 32, 24, -9, -36, -28, -20, 28, -10, 4, -12, 10, 1, -17, 3, 23, -32, 3, -16
DATA -8, -39, 27, -20, -12, 36, 23, 21, -42, 10, 12, -16, -11, -25, -44, -19, -1, 16, -15, -20, -9, 35, 25, 13, -15, 11, 33, 74, 145, 74, 0, 5, -1, -6, -9, 68, -52, 20, -57, -16, 1, -70
DATA -214, -180, -15, -2, 11, -15, 52, -1, 3, 5, 4, 6, -87, -3, -20, 14, 5, 17, 3, -29, 23, 7, 4, 18, 0, 8, -19, 7, -18, -10, 4, -19, -17, -7, -19, 7, -14, -30, 16, 3, 23, 29, 10, -29, -9
DATA -9, 12, 7, 1, 16, -62, -16, 28, 16, 10, -66, 42, -8, -4, 7, -17, -54, -28, -10, -11, 37, 22, 16, 4, -15, -13, -3, 12, -5, 10, -15, -24, 11, -33, -8, 23, 27, 21, 36, 12, -23, -14, 1, -4
DATA -48, -13, 11, -18, -8, -6, -27, 11, -23, 15, -26, -17, 39, 4, -9, -13, -7, 7, 31, 54, -21, 1, -15, -36, 9, -52, -12, 10, -11, 3, 12, 18, 1, -4, 33, -7, -9, 26, -10, 40, -24, -3, -14, -4
DATA 9, 2, -3, 23, -10, -1, -32, -5, -34, -13, 4, -15, -40, 28, 4, 9, 13, -7, 5, 20, 6, -17, -8, 10, -2, -4, 8, -30, -13, -23, 10, -1, -12, 2, -7, 15, -3, -16, -9, 6, -37, 4, 5, 3, 10, -22
DATA -25, 47, -20, -6, 1, 1, -1, -8, -36, -6, 27, -31, 10, 11, 2, -2, -13, 11, -14, 5, 32, 0, 17, -37, 6, -31, 19, -19, 4, 6
DATA 884, -2158, -2360, -372, -391, -530, 515, 5813, 5101, -1589, -908, 4188, -2407, 3204, -1394, -4325, -2052, -2140, 1151, -3, 524, -894, 898, -2388, 2102, 1177, 762, 3527
DATA 4, 89, 122, -1, 7, 2, 4, -9, 4, -78, 9, -3, 4, 8, -23, 31, -34, -5, -7, -5, 78, -2, -1, -35, -18, -15, 0, -1, -31, 485, 195, -4, 14, 0, -16, 6, -6, -82, -49, -7, -41, 15, -10, -15, -47
DATA -15, 1, 2, -55, 33, 0, 1, 7, 6, -2, -11, 32, 166, -156, -3, 49, 1, -4, -4, 3, -65, -12, -8, 1, -1, 23, -26, -58, -22, 11, -11, -308, 29, -1, 12, 10, -7, -4, 4, 69, -29, -53, 15, 382, 1
DATA -34, 55, 46, -15, -8, 1, 20, 22, -22, 2, -12, -36, 12, -19, 55, -34, 0, -65, -13, -60, -23, 24, 16, 5, 4, 7, -9, 1, 2, -5, -9, -69, -1, 0, -30, -11, -17, -29, -14, -25, 1, -17, 16, -23
DATA -1, -48, 2, 0, 6, -1, -17, 71, 64, -1, -5, 0, -2, 2, 0, -109, 33, 3, -29, 7, -29, -34, -5, -31, 3, 8, 8, -4, 0, -21, 7, -8, -4, 5, 27, 63, 4, 1, -13, -1, 2, -4, 8, -20, 5, -3, 35, 4
DATA -41, 4, 3, -46, 0, -2, 6, -12, 1, -52, -6, -5, 0, 1, -57, 96, 81, -3, -35, 0, 0, 18, -28, -29, -7, 5, -18, -2, -36, 2, -23, -47, 2, -20, 42, -32, -1, -32, 12, 9, -3, -6, 13, 42, 219, -8
DATA 246, 2, 6, 1, 11, -69, 13, -4, -14, -89, 1, -14, -52, -20, -9, -1, 12, -39, -1, -35, 3, 7, -2, -1, -3, -121, -63, -1, -6, 0, 0, 0, 0, -34, 10, 1, -20, 1, -24, 28, 31, -2, 1, -1, 0, 0, 0
DATA -23, -1, 0, 0, -2, -36, 483, 72, 0, -53, 0, 1, -9, 43, -24, 18, 3, -7, 2, 11, 15, 0, -4, 1, 15, 3, -21, 0, -50, 3, -1, -1, 10, -1, -91, -210, 4, -550, 0, 0, 2, -3, -17, 0, 1, -36, -2
DATA -9, 32, 23, 18, 2, 1, 24, -10, 0, -31, -8, 0, -8, 1, -2, 388, -60, 16, -327, 7, 25, 4, -9, 29, 178, -12, -24, -17, 4, 1, -7, 3, -6, 665, -61, -13, -10, 14, 23, 2, -16, -50, 1, 69, -19
DATA 22, -34, 10, -37, -17, 0, -14, -20, -6, -2, -5, -41, 55, 10, -17, 14, -4, 12, 34, -9, -48, -7, 12, -7, 3, -4, 428, -98, 0, -278, -7, 26, -13, 3, 4, 176, -8, -10, 9, 4, -41, 21, -58, -56
DATA 718, -17, 27, 16, 27, -3, 12, 45, -44, -5, 385, -54, -22, -299, 22, 67, 22, -33, 40, 201, 31, 24, -13, 6, -30, -17, -17, 17, 699, -58, 10, -4, -9, 20, 4, 12, -17, -14, 106, -18, -18
DATA -17, -11, 13, 9, -26, 20, -1, 18, 20, 2, -3, 2, -6, -20, -37, 24, 12, -32, 21, -5, 22, 8, -27, -1, 24, 29, -48, -8, 41, 0, 29, 8, 21, 33, 27, -18, 31, 2, -1, -19, 40, -12, 18, -19, -8
DATA -2, -9, -59, -15, -23, 32, -4
DATA -6256, 1669, 1052, 6467, -22835, 7477, -1312, -2563, 905, -6725, 69, -5401, -1028, 6539, -942, 0, -1676, -2680, 4168, 482, 3279, -878, 6957, -1088, 2437, 470, 5122, -1165
DATA -43, 6, 14, 19, 5, -32, -81, -4, -25, -12, 3, -20, -4, 0, -7, -1, 0, 15, -6, 6, 16, 12, -81, 44, 0, -1, -2, 2, -1, 55, -6, -58, 13, -22, 0, -20, 12, 11, 66, 0, -10, 21, -38, 39, -29, 27
DATA 42, 4, -2, 33, 36, -5, 35, -9, 0, 12, -8, -54, 6, 38, 1, -4, -11, 8, 2, -30, 50, 14, -39, -1, 16, -5, -29, -37, -12, -3, -5, -33, 1, 1, 0, -1, -82, -3, -12, -15, -19, -39, -20, 12, 38
DATA -49, -16, -6, 42, 4, -9, -30, 11, -52, 6, -18, 10, -21, 12, -55, 28, 58, -6, 25, 36, 17, 62, -18, -2, -6, 17, 32, -13, -21, 1, 0, 0, 0, -1, 31, 10, 4, 3, 24, 27, 21, 6, -60, -12, 28, 6
DATA 20, -10, 15, 12, -2, 10, 31, 2, 32, -44, 44, -28, -48, 3, -3, -17, 3, 31, 43, -8, 3, -5, 22, 49, 58, 56, 18, 11, -34, 46, 32
DATA 2120, 3756, 835, 1268, 2602, 1142

PreflopNNData:
DATA 0, 0, 6, 17, 35, 46, 52, 121, 128, 0, 0, 15, 79, 102, 111, 126, 128, 128, 0, 0, 57, 128, 128, 128, 128, 128, 128, 0, 0, 10, 51, 75, 104, 128, 128, 128
DATA 123, -93, 11, 83, 118, -94, -146, 123, 122, -44, -97, -68, -49, 69, -43, 249, 105, 9, -6, 8, 32, -112, -105, -10, -139, 107, -93, 15, 59, 18, -43, -88, 90, 127, -7, -114, 22, -33, -186
DATA -99, 6, -174, 7, 57, 74, 89, 29, 11, -18, 6, 65, 8, -19, 12, -4, 8, 13, -16, 4, -7, 4, 11, 26, -1, 26, 19, 4, 31, 2, 3, 8, 9, 9, 7, -2, 8, -8, -18, 7, -14, 5, -7, 53, 2, -23, -1, -8, -6
DATA -3, -15, -8, -10, 14, -9, 13, 36, -14, 81, -24, -68, -24, 67, 9, 128, 26, -35, 70, -49, 237, -64, -98, -17, -11, 38, 543, -39, -335, 90, -11, 24, 87, 40, 57, -69, -67, -64, -107, 39
DATA -19, 75, -59, 51, -286, 63, -15, -32, 104, -11, -524, -58, 66, -104, 0, -47, 23, 16, 113, -21, -8, -46, 18, -42, 7, 61, -15, 30, 33, -17, 28, 4, -35, 35, -26, -117, -4, 3, -60, 13, -19
DATA -45, 13, -18, 27, 41, -7, 31, -59, 29, -83, -3, 72, -6, 28, -586, -4, -21, 26, 25, -58, 29, -34, 4, 12, 3, -10, 53, 134, 41, -79, -119, -5, 25, 0, 35, -79, 32, 55, -65, -52, 45, 20, -52
DATA 48, -41, -6, -98, 35, -37, -120, 51, -10, -68, -76, 18, -3, -68, -745, -149, -38, 115, 30, 2, -25, 76, 30, -49, -74, 5, -52, 48, 1, -1, 0, 0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 2
DATA 0, 0, 1, 1, 0, -2, 0, 0, 0, 0, 0, -1, 1, 1, 0, 0, -1, 0, 1, -1, 1, 0, 0, 0, 0, 1, 0, 0, 12, 11, 0, 31, 14, 0, 23, -3, 26, -8, -9, 7, -1, -2, -15, 4, 7, 2, 9, 53, 0, 21, 9, 5, 50, 22
DATA -19, 10, -4, 3, 15, 10, 4, 33, 8, 3, 1, -1, 0, -14, 5, -18, 0, 5, -2, 5, 5, 1, 11, 45, -3, -10, 0, 1, -2, -1, 8, 0, -6, 0, -2, -2, 0, 3, 2, 1, -1, 12, 1, 11, -3, 4, 18, -5, -6, -3, 1
DATA -1, 6, 0, 4, 0, 1, 0, 0, 1, 0, -1, -3, 0, -2, 1, 0, -1, 2, 1, 20, -41, -1, -13, 18, -2, -2, 0, 11, 0, -15, 1, 3, 2, -2, 1, 3, 1, -4, 20, 1, 12, 0, 6, 1, -14, -7, -4, -1, -1, 0, 3, 2, 1
DATA 0, -1, 1, 0, 1, 0, 1, -2, -8, 0, 0, -2, -1, 0, 2, -17, 2, 18, 50, -4, -9, -1, 7, -2, -13, 1, 0, 2, -2, -3, 4, 1, -3, 8, -1, 16, 2, 6, 2, -5, -3, -1, 0, -1, 7, 1, 2, 18, 2, 1, 0, -1, 0
DATA -1, -2, 2, 1, -2, 0, 4, -3, 2, 6, 29
DATA -177, 2217, 490, 7042, 1878, 3471, 13702, -1113, 1091, 914, 4736, 4011, 3105, 7480, 5306, 9182, 3025, 7421, -1490, 20070, 4942, 5847, 8982, 1801, -1937, 6478, 4506, 7609, 4169, 6009
DATA 18883, 1580, 4623, -7624, 6825, 8213, 6101, -2209, 4223, 8615, -582, 3364, 7509, 5663, -974, 4280, 4355, 4026
DATA 11, 6, 57, 6, 5, 49, 149, 165, -5, 8, -4, 5, 184, -19, 74, 101, -49, -25, 406, 68, 592, 56, 40, 6, 137, 18, -2, 79, 51, 73, 227, -2, 50, -76, 564, -8, 532, 64, 37, 361, -1, 57, 767, 51
DATA -211, 49, -123, -30, -41, -32, 12, 19, 38, -7, 233, 188, -23, 122, 37, 32, 114, -11, 142, 145, 11, 9, 429, -15, 559, 32, -26, -7, 73, -2, 59, 109, 4, 91, 243, 20, -15, 91, 320, 143, 554
DATA 42, 35, 179, 9, 362, 816, 51, 86, 116, 69, -21, 19, 12, -9, 24, 28, 7, 222, 320, 11, -28, 7, 61, 168, -7, 59, 179, -10, -2, 449, 8, 604, 94, 25, 8, 165, 29, 24, 8, 22, 38, 305, 24, 55
DATA 54, 593, -16, 567, 27, 17, 203, 1, 28, 832, 15, 16, 96, -54, 1, 29, -7, -58, 29, 32, 25, 129, 328, 50, 55, 55, 109, 187, 26, 79, 114, 10, -54, 449, -43, 613, 32, -14, 10, 153, 18, 152
DATA 55, 61, 71, 225, 8, 7, 228, 563, 61, 563, 89, 14, 150, 64, 28, 751, 54, 124, 100, 4, -49, -3, 7, -11, 11, 36, 38, 205, 216, 6, -3, 7, 57, 156, 8, 49, 147, -2, 1, 411, 1, 588, 60, 8, 17
DATA 98, 17, 105, 11, 6, 33, 229, 7, 38, 25, 516, 67, 546, 29, 27, 155, 5, 99, 811, 24, 29, 94, -28, 4, -50, -52, 5, -3, 35, 2, 237, 230, -32, 53, 50, 77, 151, -17, 94, 131, 14, 5, 424, -11
DATA 541, 70, -53, 29, 111, -3, 35, 35, 0, 56, 279, 30, 9, 103, 297, 89, 535, 80, 35, 168, 0, 291, 795, 13, 85, 51, 39, -15, 13, 8, -11, 17, 32, 35, 180, 269, 3, 4, 31, 59, 161, 6, 89, 146
DATA -1, 1, 440, -2, 605, 48, 11, 12, 121, 19, 49, 35, -6, 44, 262, 8, 31, 33, 472, 95, 552, 35, 22, 168, -7, 96, 838, 21, 35, 49, -5, 4, 29, 29, 2, 17, 18, 31, 97, 290, 17, 10, 20, 54, 167
DATA 15, 47, 140, 4, -9, 498, -15, 579, 53, -6, -6, 119, 13, 94, 11, -2, -3, 196, 14, 33, 80, 600, 68, 506, 32, 26, 138, 25, 126, 770, 30, 81, 98, -41, 4, -2, 1, 23, 10, 12, 44, 168, 231
DATA -34, 65, 32, 105, 149, -4, 34, 78, 23, 6, 434, -4, 498, 75, 16, -4, 120, -6, 165, 3, -16, -45, 126, -2, 13, 7, 382, 166, 528, 58, 34, 162, 7, 334, 830, -12, 26, 90, 15, 7, 32, 40, -9
DATA 28, 33, 56, 116, 312, 38, 58, -20, 109, 141, 19, 96, 70, 5, -10, 458, -10, 549, 65, 4, 17, 93, 37, 96, 31, 36, 6, 188, 21, 42, 62, 511, 92, 544, 60, -15, 143, 38, 116, 761, 65, 71, 131
DATA -49, -4, 33, 17, 4, 40, 23, 47, 138, 297, 46, 23, 21, 105, 169, 17, 59, 140, 32, -9, 432, -8, 566, 46, 14, 12, 161, 19, 79, 8, -4, 47, 137, -10, 55, 91, 473, 56, 507, 39, 12, 181, 12
DATA 144, 720, 28, 47, 117, -20, -2
DATA 16051, 13987, 7757, 16936, 15014, 17116, 31447, 42905, 12731, 11217, 14989, 18333, 31381, 16225, 17381, 31010, 16005, 15216, 69146, 14877, 82860, 19905, 14980, 10716, 25013, 16548
DATA 22202, 16743, 15322, 15524, 44861, 13399, 16207, 16822, 80762, 22700, 80623, 13786, 15663, 36253, 12332, 24162, 112731, 17670, 17628, 24081, 12096, 11317
DATA 83, 48, -122, -151, -36, -206, 34, 12, -74, -29, 18, -171, -56, 47, 102, -75, -63, 19, -111, 65, -174, -20, -4, -39, -176, -10, 33, 84, 36, 40, -40, -22, -20, -77, 69, -287, -42, -77
DATA 24, 45, 45, 41, 25, -36, 100, -51, 92, -13, 17, -45, -26, -12, 2, -14, 9, -15, -24, 8, 16, -21, -43, -6, 26, 5, 46, -4, -13, -30, 12, -10, -23, -35, 105, 58, 120, -18, -71, -59, 154, 22
DATA -28, 12, -18, 79, -45, 79, 59, -53, -52, -7, -66, -22, -76, 47, -86, -13, 31, 5, -14, 17, -79, -7, 75, -42, 8, -10, -94, 29, -7, 143, -55, -3, 5, -89, -26, -18, -19, 23, -91, 36, -93
DATA -90, 15, 91, 81, 58, -29, -90, 75, -9, 20, -22, -3, -47, -64, 38, 54, 94, 87, -8, 92, -43, 72, 30, -100, -26, 102, 135, 103, 185, 59, -75, 44, -4, -22, 55, 36, -57, -60, 17, 52, -89
DATA 146, -27, 80, -7, -73, 9, -178, 14, 101, -2, 123, -9, -53, 73, 7, -371, 215, -658, -119, -240, 35, 38, -186, 59, 24, -9, 104, -115, 127, 55, 11, 74, -117, -59, 7, -98, -10, -17, -57
DATA -23, 137, -313, 33, -41, 24, -28, -93, 97, -99, 32, -106, 21, 85, -48, 114, -48, 82, -30, -84, 0, 147, 62, 41, 31, -75, 148, -127, 216, 26, 16, 65, -90, 13, -56, 93, -35, -163, 25, -123
DATA -5, -13, 35, 35, 75, -58, -34, 13, -17, 0, -107, 40, -53, -41, 55, 29, 44, 120, 20, 44, -14, 38, 24, 390, -138, 65, 160, -148, 28, 297, -44, 50, 147, -192, 381, -102, 346, 57, 217, -1
DATA -142, -11, 84, 144, -96, -274, -21, -117, 97, -92, 34, 70, 0, -58, -22, -49, -99, 92, -326, -4, -78, 75, 60, 17, 30, -6, 72, 108, -4, 87, -72, 157, -15, -95, 22, -55, -121, 114, -23, 65
DATA 105, -101, 271, -12, 98, -81, -35, -90, -46, -84, 82, -47, 45, -112, -14, 150, -10, -23, -32, -72, -4, 106, 56, 10, 85, -157, 305, -32, 108, -36, 2, 51, -83, 1, 24, -18, -6, -156, 46
DATA 23, 79, -43, -86, 90, -54, 16, 87, -5, 77, 37, -2, 163, -9, 21, -64, -139, -46, -30, 40, -62, 90, -32, -20, 112, 71, -72, -32, -84, -2, 16, -85, -55, -40, 33, -213, 42, 55, 73, -16
DATA -110, -14, -12, 18, -50, 3, -19, -54, 13, 18, -21, -20, 35, 21, 55, 4, 25, -2, -22, -16, 33, 60, -19, 48, -3, -38, 41, 24, 32, -33, -128, -5, -156, 116, -250, -507, 49, -263, 34, 173
DATA -116, -151, 165, -506, -20, -75, 76, -250, -70, 66, -174, 18, -166, 124, 100, -145, 89, -109, -3, 32, -29, 15, 50, -34, 88, 21, -46, 97, 115, 117, -120, 6, 37, -43, 44, 10, 3, -2, -100
DATA 11, 665, -714, -8, 29, -52, 35, 425, -16, 707, 663, -635, 723, 41, 574, -606, 39, -75, -467, 47, 4, -19, 4, -502, 578, -203, 38, 28, 10, -7, 106, 7, -36, -8, -118, 20, -240, 16, -66, 22
DATA 39, 20, 41, 78, 3, 78, -48, 60, -19, 60, -61, 6, 37, 63, 89, 3, -24, 37, -16, -68, 30, 45, -67, -39, 39, 44, 5, 84, 39, 105, -13, -60, 8, 0, 37, 20, -40, -15, -27, 16, 46, -2, -14, 43
DATA -73, 19, -25, 30, -19, 49, 35, -15, 16, 18, -1, 6, -12, -45, -173, 96, 99, -48, 79, 38, -52, 14, -42, -56, -61, 39, 31, -45, 14, 114, -18, 56, -100, 47, -37, 76, 87, -66, 68, -57, -59
DATA 71, -49, -43, 18, -27, -61, 79, -164, 202, -58, 3, -97, -46, -3, -1, 41, -131, 114, 27, -8, -135, 14, -11, 89, 227, -3, -69, 9, 62, -52, 158, -79, 95, -253, -29, 92, -17, 25, 85, -4
DATA 181, 9, 113, -7, 235, -68, 8, -120, 31, -98, 328, 122, -45, 119, -107, 472, 7, 126, 6, -142, -50, -359, -76, -48, -86, 65, -286, -6, 92, 19, -53, -67, 6, -116, 99, 33, 25, 85, -31, 220
DATA -17, 37, 24, -13, -133, -194, -95, 5, -139, 70, -118, 9, 140, -7, -41, -76, 4, 8, 112, 66, -30, 39, -51, 155, 126, 79, 18, -42, -37, -205, 35, -66, -69, 52, -208, 45, 208, -38, 60, -65
DATA 44, 106, 160, -3, -17, 154, -66, 393, 73, 73, 0, -19, 63, -250, 237, 0, 49, 33, -371, 38, -165, -40, 17, -14, -19, 49, 33, 55, -22, -3, -1, -52, -59, -56, 19, 12, 33, 18, -1, -23, 67
DATA -15, -2, 27, 60, 43, -113, -34, -24, -87, 66, -9, -26, 6, 15, 8, 180, -21, 27, -40, -185, -5, -8, 118, -108, 37, -12, -39, -13, 56, 117, 133, 60, -3, -90, -43, 26, -119, 294, -390, -115
DATA -84, 1, 49, -330, 53, -25, -6, -77, -120, 84, -28, -26, 162, 37, 34, -61, 118, 287, -50, -273, -305, 58, -297, 347, -242, 308, 72, 340, -160, 454, -17, 26, 43, -309, -101, -54, -2, 11
DATA -33, 145, 1, -39, 27, 26, 0, 120, 15, 151, -251, 37, -16, 22, -15, 102, -44, 57, 55, -4, 35, 337, -475, 294, 56, -98, 116, 224, -101, 288, 255, -167, 790, 394, 198, -274, -44, 40, -860
DATA 109, -219, -90, -25, -519, 285, -145, -61, -5, 57, 6, 21, 1, -47, 22, -24, 5, -87, -83, -33, 3, 21, 56, 49, -13, 48, 72, 2, 106, 6, 100, -67, 38, -9, -22, 110, 28, 32, -72, 23, -42, 50
DATA -100, 130, 52, 59, 47, 10, 79, 10, 134, -33, -69, 37, 51, -33, 8, 117, 42, 103, -77, -23, 18, 96, -102, 262, 143, -42, -84, 7, -285, -28, 97, 358, 55, 73, -50, 65, -79, 22, 1, -24, -55
DATA 26, -34, -38, -11, -84, 35, -307, 2, 1, 11, 29, -12, 54, -4, -4, 9, -26, 92, 15, 323, -137, 7, 53, -114, 47, 233, 78, -36, 1, -172, 258, -165, 353, 118, 129, 144, -27, 7, -51, 186, -110
DATA -202, -4, 421, -531, 400, 135, -117, 189, 302, -179, 565, 312, -317, 721, 78, 295, -508, 59, 124, -416, 99, -214, -11, -91, -554, 350, 134, -24, -34, -60, -12, -77, 210, 9, -50, 46, -66
DATA 265, 128, 112, 1, -64, -76, -366, -11, -26, -127, 33, -94, 18, -30, 66, 61, 57, -69, -75, -18, 46, -26, -274, 185, -512, 8, -49, 71, 5, -65, 37, -1, 22, 8, -196, 43, -148, 212, -496
DATA 328, -52, 4, -33, 411, 20, 338, 185, -83, 545, 75, 176, -214, -56, 33, -623, -142, -224, -118, 66, -266, 164, 26, -12, 6, 15, -6, 8, -28, 0, 9, -7, 11, -17, 12, -6, 31, -3, -35, -3, 34
DATA 31, -15, 22, -60, 2, 47, -17, -15, 41, 36, -7, -13, -30, -5, 24, 3, 33, 30, 32, -17, 42, 18, 27, -37, -3, 21, 22, -61, 19
DATA 6548, 2278, 4211, 3380, 3686, 5618, 6750, 3366, 6804, 3756, 3009, 2885, 6190, 8376, 3507, 4445, 3413, 895, 4330, 5674, 5949, 5765, -4357, 5221
DATA 19, -9, -765, 159, -3, -52, 726, -12, -11, -240, -808, -316, -24, 33, -83, -541, 38, 110, 492, -445, -18, -52, -287, -440, -16, -72, -98, 140, -3, -86, 533, 616, -12, 67, -719, -107, 29
DATA 183, -976, 13, -18, -5, 782, -103, -2, -12, -940, 15, -44, 483, -86, 82, -32, -27, -736, 281, -6, -143, 817, 42, 31, -68, 65, -536, 46, -484, -301, -259, -15, 35, 72, -752, 39, -53
DATA -265, -325, -3, 265, 618, -42, -7, -21, 36, -639, -1, 393, -33, 755, 32, 80, 174, -663, 14, -78, -691, 43
DATA -411, -2240, -22380, 627

PostflopNNData:
DATA 0, 0, 9, 31, 43, 63, 99, 128, 128, 5, 9, 14, 19, 24, 30, 35, 39, 44, 40, 41, 44, 48, 54, 60, 65, 68, 70, 0, 6, 42, 81, 115, 128, 128, 128, 128, 0, 57, 128, 128, 128, 128, 128, 128, 128
DATA -55, 51, 77, 19, 37, 38, -3, -63, -13, -20, 5, -100, 88, 37, -68, 33, 3, -4, -30, 84, -119, -10, 11, 31, 81, 36, -7, 59, -62, -20, -63, -7, 33, 3, -30, 69, -22, 53, 3, -22, -92, -5, 109
DATA 14, 15, -37, 33, -168, -80, 42, 11, 20, -21, 13, -12, -5, 2, 14, -12, 3, 3, 3, -41, -18, 5, -50, -15, -6, -27, -12, 32, -9, 18, -39, 1, 8, -45, 2, -1, -5, 12, -2, 7, 4, -1, -30, -3, 33
DATA 7, -33, -1, -10, 11, -12, -30, -17, -35, 33, 27, 3, -14, -25, -18, 21, -10, 15, -15, 11, -5, 27, -7, 65, -20, -1, -12, 24, 68, 57, 1, 15, -8, 11, 5, 27, -23, -19, 5, -23, 11, 7, -64
DATA -11, 21, 2, -8, 49, -6, 11, 19, 24, -10, -12, -7, -7, 122, -30, 4, 0, -91, -10, 183, 3, 20, -13, 43, -16, 3, 46, 8, 29, 47, 72, -114, 10, 5, 140, 3, -21, -29, 86, -53, 23, 25, 28, -25
DATA 6, -74, 45, -12, -94, 5, 20, -21, 11, 8, 5, -15, -44, 37, 1, 12, -30, 27, -57, -10, -62, 59, 14, -27, -29, 8, 22, -411, 7, -57, -8, -7, 18, -379, 35, 1, -52, 2, -10, -10, 49, 26, -21
DATA 374, 45, -27, -17, 74, 228, 111, -335, 22, 18, -2, 76, -21, -35, 53, 1, -24, 1, 31, 78, 7, -9, -25, 0, -29, 37, 41, -19, -62, -22, -52, 0, 17, 56, 63, 39, -79, -21, 7, 90, -277, 36
DATA -105, -2, -17, 28, 36, -22, -1, -7, -22, 21, -39, 30, -6, -1, 20, 67, 32, 30, -19, -22, -43, -47, 108, -36, 2, -56, -24, 158, -26, 33, 2, 35, -4, 58, 39, -15, 14, -3, -2, -51, -36, -23
DATA 17, 102, 2, 43, 104, -12, 13, 17, -63, 11, -15, 45, 1, 44, 26, -19, -3, 17, 1, -3, -47, -21, -78, -1, 8, 33, 8, 14, -20, -51, -22, 22, 26, 24, -1, 2, -1, 6, 0, 29, -24, 2, -3, -4, -1, 5
DATA 4, 2, -3, -51, 0, 6, 1, -1, -6, 0, 16, 46, -1, 11, 1, 47, 4, -28, -2, 2, 0, -1, -1, 3, 1, 2, -49, -8, -1, -1, -2, -14, -10, -5, -34, 6, 22, 6, 16, 10, 6, 24, 166, -18, 33, -23, 5, -11
DATA 4, -44, -22, -10, 0, 6, -80, 6, 5, 137, 6, -1, -32, 9, 6, 5, -21, -15, 11, -21, 2, 1, -81, -38, -2, 0, 20, 50, 8, -21, 6, 8, 23, 2, 6, -2, 21, -1, 0, -3, 2, -5, 21, 3, -13, 6, 0, 10, 0
DATA 10, -4, -12, 1, 52, 3, 2, -5, 1, -4, 17, 0, -1, -1, -4, 0, 18, 0, 0, -4, 1, -1, 1, 0, 0, 6, -9, -7, -3, 1, -20, 18, 10, 27, -9, -18, 4, 3, 8, 0, -11, 3, 11, -37, 23, -1, 6, 1, -5, -14
DATA -6, 0, 4, 0, 3, -12, 0, -34, 10, 8, 5, 0, 39, -13, 22, -5, 1, 4, -1, 1, -2, -1, 0, 31, -8, -1, -3, 14, -15, -2, -13, 23, 24, -41, 2, -8, -7, -13, 31, -14, 5, -11, -18, -1, -10, 3, 17
DATA -11, 14, -1, 5, -7, -1, -2, -3, 0, 62, -21, -3, 2, 47, 17, -15, -5, 0, 4, -2, -6, 2, 1, 7, -1, 13, 6, 12, 25, -48, -8, 0, 32, -1, -3, 8, -7, -8, 2, -7, 25, 45, -15, 31, -2, 18, 2, 29
DATA 90, -5, 0, 32, 6, -3, -25, -4, -27, 27, -3, -30, -1, -1, -25, -4, -15, 3, -4, -1, -5, 6, -2, -13, -16, -23, -15, -78, 5, 1, -52, 28, -6, -5, 10, -8, -10, -4, 12, 20, 27, 4, 22, 27, -1
DATA 18, -1, -16, -12, 22, 0, -22, 1, 3, 4, 6, 10, 25, 17, -9, 0, 29, 16, 7, 0, 1, -8, -1, 2, 0, 0, 4, 10, 3, -8, 8, -7, -2, -11, 8, -12, -25, -10, 4, -7, -11, 5, 4, 10, 5, -14, 1, 0, 0, 0
DATA -21, 1, 5, -1, -9, -1, 1, -1, 1, -5, 31, 17, 1, 1, -6, 1, -54, -3, 3, -2, -1, 0, -3, 0, -12, -46, 4, 0, 1, -12, -21, 21, -19, 9, -2, -3, -16, -5, 2, -7, 20, 21, 4, 15, 16, 0, 9, 11, -21
DATA -5, 1, -1, 38, 9, -8, -25, -22, -40, 54, -9, 8, 1, -2, 22, 10, -5, -5, 0, -2, 43, 1, 0, -4, -28, 17, -11, 10, 4, -17, -51, -20, 10, 5
DATA 2133, 3241, 984, 5505, 5997, 4918, 6934, 11503, 3607, 5399, 3705, 9498, 7222, 6372, 2529, 5322, 1711, 4698, -8061, 3703, 4639, 605, 3162, 7827, 4195, 1399, 6925, 6460, 5771, 2651, 3010
DATA 2706, 2936, 1444, 6730, 5514, 6834, -1502, 1169, 5296, 5382, 6583, 4264, 2796, 4052, 4367, 4629, 2234
DATA 13, 4, 3, -19, 10, -11, 6, 23, 15, -7, 409, -3, 35, 2, -6, 24, 418, -14, 125, 33, 101, 61, -34, -1, -13, 10, 212, -3, -7, 9, 1, 74, 23, 424, 42, 25, 107, -8, -9, 29, 68, -9, 4, -12, -48
DATA -29, 15, -3, -27, 20, 20, 22, 14, -2, 24, 10, -18, 6, 454, 41, 72, -22, 5, 5, 462, 1, 250, 21, 108, 55, -23, -1, 15, 15, 188, 27, -15, -20, 11, 126, 81, 420, 59, -11, 28, 7, 14, -6, 47
DATA -11, -3, 26, -169, -4, -43, 33, 14, 6, 4, 29, -11, -7, -9, 20, -21, 1, 501, 37, -28, 24, -12, 11, 444, -7, 168, 61, 41, 44, -20, -12, 35, 42, 170, -3, -2, -18, 36, 74, 72, 476, 66, 72
DATA 40, 28, -27, 21, 16, -12, 14, -17, 5, -31, 29, 32, 16, 4, 8, 3, 10, 1, 0, 16, -3, -81, 448, -4, 18, 4, -4, 8, 421, -17, 141, 73, 78, 30, -32, -5, 8, -1, 208, 28, -1, 2, 1, 97, 71, 404
DATA 5, 29, 80, 3, 0, 5, 30, -7, 8, 15, -6, 11, -3, 18, 16, 24, 16, 3, 14, -10, -6, 14, 7, -25, 428, -12, 53, 3, -7, 15, 425, -16, 79, 112, 51, 42, -27, -4, 1, -10, 253, 23, 1, -24, 3, 62
DATA 59, 427, 14, 39, 81, 5, -13, 8, 5, -11, 13, -5, -10, 2, -74, 16, 2, 18, -9, 20, 7, -1, -6, 12, -3, -9, 424, 17, 71, -3, -17, -19, 423, 1, 149, 83, 25, -18, -5, 5, 10, 0, 213, -16, 0
DATA -16, 3, 97, 71, 434, 4, 72, 77, 12, -29, -2, 27, -11, 11, 7, -19, 17, -85, -1, 40, 13, 18, 36, -2, -1, -28, -6, -1, -63, 452, -18, 61, 43, 28, 10, 441, 23, 251, 69, 75, 51, -10, -4, 10
DATA 0, 201, -4, 18, 5, 27, 73, 47, 394, 47, 27, 36, 7, 6, 15, 21, -22, -18, -11, 38, 8, -48, 49, 31, 36, 39, -7, 18, -29, 3, -26, -43, -89, 494, -99, 126, 1, 59, 8, 425, -5, 76, 107, 107
DATA 82, -37, -21, -15, -18, 209, 22, 29, 5, 2, 60, 49, 431, -25, -34, 78, 2, -1, 23, 72, -3, -3, -26, 45, 12, 25, 27, -81, 5, 14, 0, 20, 29, -9, 78, -9, -40, 401, 5, 104, 18, -135, -7, 407
DATA -54, 71, 93, 20, -12, -21, -27, 24, 33, 212, 22, -3, 15, 11, 79, 90, 415, -15, 26, 49, 5, -7, 12, -21, 72, 66, -24, -195, -22, -48, 31, -16, 11, 17, -9, 14, 11, 12, 10, -13, -66, 452
DATA 26, 76, -18, -15, 1, 403, -31, 119, 84, 48, -21, -26, -16, 8, 19, 205, 29, -3, -41, 7, 84, 66, 410, -4, 28, 106, -5, 3, 34, 57, -8, 19, -18, -51, 7, -16, -14, 40, 22, 11, 44, -5, -20, 2
DATA 2, 4, -23, 493, 8, 52, 17, -7, -12, 420, 2, 177, 61, 65, 48, -21, -11, 14, 0, 216, 20, -4, 2, 14, 86, 64, 413, 48, 48, 53, 16, 7, 24, 29, -6, 19, 9, -33, 1, -27, 14, 11, -14, 20, -8, 20
DATA -3, 6, 28, 2, -76, 411, 0, 8, -24, 4, 14, 404, -21, 75, -22, 68, 41, -10, 0, -7, 22, 250, 15, 28, -6, 14, 88, 47, 412, 29, -9, 154, -4, -16, 42, 115, -5, -17, 3, -31, -8, 86, -3, 5, 31
DATA 7, 6, 4, -6, -4, 18, -10, -50, 450, 7, 68, 12, 1, 11, 401, -17, 99, 101, 55, 38, 18, -9, 2, -4, 204, 8, 0, -6, -8, 66, 41, 389, 2, 62, 52, 8, -30, 9, 33, -12, 14, -13, -11, 13, -59, 10
DATA 17, -3, 9, 1, 3, 23, -29, 1, 2, -19, 440, 24, 25, 6, 2, -5, 415, -11, 223, 15, 72, 79, -7, 18, 17, 22, 150, 13, -11, 6, 22, 80, 76, 441, 78, 31, 57, 26, -7, 11, 18, -16, 14, -13, 13, -2
DATA 19, -2
DATA 16694, 12089, 9984, 13308, 13333, 10506, 12598, 16137, 10541, 12130, 69717, 14676, 17002, 11399, 9897, 8317, 66168, 10562, 28627, 17177, 20734, 14830, 8351, 11525, 12515, 10602, 37717
DATA 11932, 11705, 9584, 15073, 19933, 15551, 64839, 16319, 14622, 16799, 10563, 9154, 12121, 14605, 10820, 11379, 9349, 9181, 12771, 5743, 10843
DATA -4, 6, 17, -72, -24, -44, 3, 5, 8, 0, -12, 1, -13, -16, -1, -10, 35, -27, -46, 0, -18, 206, -6, 21, -29, -32, 42, 29, -22, 3, -8, 28, -11, 5, 50, -1, 35, 9, 27, -9, -9, -32, -41, -5, 35
DATA -62, -63, 38, -5, 28, 34, -44, 16, 31, -22, 10, -46, 1, 49, 8, -26, 4, 8, 37, -28, -6, -5, -25, 49, -113, -56, 49, -88, -25, -17, 33, -36, -17, -28, 69, -14, -8, 63, -3, 40, 40, 96, 6
DATA 13, -41, 17, -55, 2, -34, 32, -7, 2, -19, 17, 3, 34, -37, -1, -74, 5, -31, -83, -17, -3, -9, -114, -49, -72, 27, 6, 4, 5, -90, 5, 10, -11, -28, 24, -8, 3, 39, 0, 27, 6, -14, -2, -5, 17
DATA 9, 2, -17, -16, 2, 12, -47, -7, -22, 39, -41, 2, -8, -13, 37, 1, 38, -24, 24, -14, 1, 29, -3, 32, 32, 32, -31, -3, 10, 15, 22, -30, -5, 55, -56, -18, -10, -30, 58, -3, -27, 17, -12, 3
DATA 26, 24, -20, -24, 53, 17, -47, 9, -31, 6, -23, -26, 39, 47, -57, 4, 27, -2, 13, -24, 13, 8, 13, -27, 32, -25, 5, 37, 8, -5, -29, 3, -3, -35, 19, -12, 51, -12, 4, 16, 10, -24, -43, -3
DATA -49, -5, 21, 2, -9, -12, 5, -11, -2, 19, -32, 11, -29, 17, -29, -75, 39, 20, -7, -3, -12, 219, 2, -127, -26, -496, 249, 225, 221, 284, 1, 65, 52, 366, -33, -42, 12, 122, -8, -73, -41
DATA 26, -88, 22, -6, 14, -91, 44, 9, -7, 25, 17, -1, 30, -125, -9, -36, -3, -48, 10, -12, 14, -35, 20, 74, 21, 45, 11, -8, -18, -73, 45, 29, -8, 4, 2, 27, 30, -124, 53, 7, 29, 18, 2, -18
DATA 19, 3, 3, -53, -74, 61, -57, -2, -6, -48, -28, -11, -47, 44, 54, 15, 22, -3, 7, -48, 45, 29, -15, -16, 4, -14, 3, 25, -78, 12, -10, 12, 13, 95, -30, -30, 40, 13, -21, 37, 7, -6, -12, 85
DATA 10, 14, 9, 0, -90, 8, 4, 117, 46, -30, 11, 15, 4, 30, 15, -14, 20, 19, 5, -26, -6, 11, -8, 33, 8, -3, 20, -16, -22, -14, -10, 3, -7, -13, 24, -107, -84, 158, -414, -281, -100, 227, -76
DATA 333, 302, -37, 104, 138, 599, -277, 66, -34, -50, -3, -170, -25, -74, -43, -10, 13, 21, -35, -7, 13, -1, 23, 13, 22, 9, 11, 2, 0, 11, -5, 44, 21, 9, 8, -8, 73, 31, 5, 6, -51, 4, 199
DATA -56, -109, 15, 0, 16, -16, 11, 17, 20, 116, 21, 54, 5, 10, -96, -32, 92, -112, 30, 39, -24, 37, -15, -84, 29, -9, 0, 36, 21, -16, 23, -18, 10, -12, 19, 14, -36, -43, -29, 1, 48, -118
DATA -57, 92, 13, -3, -23, 198, -15, 1, 11, 38, 2, 10, 41, -23, -16, 55, 54, -27, 22, -17, -82, -21, 24, 118, 13, -39, -22, -39, -36, 109, 20, 16, -9, 22, -6, -14, -1, -8, 0, 28, 13, 13, 56
DATA -2, -181, 15, -10, 64, -40, 19, -14, 34, 3, -20, -11, 24, 35, 28, 8, 30, -9, -2, -18, -10, -16, 12, -18, 10, 28, -41, 9, -5, 16, 8, -10, -42, 19, -20, 9, -15, -18, 17, 28, -21, 32, 7
DATA -20, -3, 12, -34, -14, 2, 29, -2, -8, 38, 46, -72, -57, 37, 18, -106, 25, 12, -21, 18, -10, -10, -27, 13, 7, -19, 11, 16, -35, -24, 17, 11, -23, -127, -6, 13, -41, 18, -27, 38, -47, 21
DATA 6, 16, 4, 30, 8, 58, -3, -3, 16, 20, 16, -15, 2, -41, -9, -18, -13, -5, -58, 28, 24, -77, 61, 16, 42, -206, 55, -64, -191, 7, -67, -30, -148, 23, -48, -12, 13, 8, 0, -1, 38, -54, -8
DATA -21, 7, 43, -1, -40, 11, 2, -20, -2, 36, 19, -24, 1, 17, -4, 19, 6, -17, -1, -37, -14, 24, -62, -3, -37, -11, 31, -24, -41, -21, 21, -14, 18, 7, -27, -15, 34, 8, 14, 0, 21, 17, 74, -45
DATA 73, 45, -21, 21, -10, -48, 28, 12, 16, -6, -32, -35, -1, -17, 28, 5, -32, -47, 14, 28, 10, -38, 13, 42, -30, -7, -11, -10, -19, -30, 8, -52, -34, 3, -94, 20, 55, -42, 45, 15, 61, -53
DATA -28, 12, -11, -45, 20, -81, 65, 128, -110, -12, 24, 28, 25, 19, 11, 31, -108, -5, 7, -90, -10, -55, -3, -100, 26, -21, -28, -5, -11, -5, -3, 9, 3, 46, 7, 34, -26, 6, -7, 42, -91, -40, 3
DATA -169, -8, -39, -20, -102, 15, -19, 5, 64, 15, 3, -149, 67, 18, -13, -73, -58, 88, -243, -65, -254, 217, 13, 173, 223, -2, 42, 84, 598, -175, 25, -3, -19, -52, -75, -2, -44, -19, 60, 0
DATA -12, -38, -16, 29, -13, -8, 8, -2, 23, -17, -8, -17, -32, -28, 13, -21, 15, -21, -17, 19, 101, -102, -10, -17, -16, 7, 25, 14, -3, -1, -47, -28, 8, 17, 14, -11, -27, -27, -60, -59, 9
DATA 29, 21, -178, -18, 25, -14, -45, 6, 147, -28, -12, 12, 11, -29, 33, -3, 39, -12, 57, 9, 45, 9, 3, -63, -14, 6, 77, 52, -39, -19, 34, 39, -49, 7, 62, 5, -70, -27, 19, -62, 69, 7, 19, -59
DATA 43, 12, -13, -59, -9, 33, -80, -28, 48, -19, 11, 13, -28, -4, 42, -1, -6, -17, 14, 3, 17, 4, 31, -17, 10, -45, 48, 16, 11, -18, -3, 13, 44, -30, -19, -23, 56, -15, -14, -14, 11, 10, 30
DATA 3, -13, -23, -9, 21, 11, -3, 43, 12, -37, 29, 10, 1, -10, 24, -33, -1, 69, -18, 14, -34, -12, 33, 14, -20, -33, -40, 13, -40, -105, 21, -13, 0, -11, -43, 44, 139, -115, 51, 17, 19, 54
DATA -32, -77, 37, 21, -4, 48, 45, -5, 8, 30, 34, 1, -10, 34, -3, 14, 10, -104, 66, -33, -8, 43, 9, -22, -15, 23, 5, -10, -16, -21, -15, -13, 20, -22, -17, -21, -25, -1, -44, -26, 2, -158
DATA -40, 44, 39, 11, -12, 17, -15, 21, -28, -18, 15, 29, 11, -18, 3, -50, -7, -36, 17, 0, -17, 19, 5, -2, -9, 58, -4, -16, 7, 18, 34, -88, -58, -29, 47, -14, -20, -3, -43, 11, -26, 20, 25
DATA -21, -5, -22, -5, 145, 14, 10, -7, 14, 7, -16, 2, -39, 14, -40, -23, 31, -49, 2, -10, -1, -59, -9, 14, 30, 17, -15, 6, 27, 6, 42, 39, 0, -4, 35, -12, -29, -16, -2, -1, -7, -6, 7, -25, 7
DATA 5, 12, 6, 5, -6, 16, 15, 47, 49, -5, -33, -22, -14, 17, -6, -25, -1, 32, 20, 38, 7, -20, 40, 28, 8, -10, 55, -21, -12, -16, 25, 121, -16, -10
DATA 3606, 3210, 4241, 5293, 3933, 2616, 2930, 4926, 4712, 5384, 5207, 2576, 3241, 4187, 5614, 1028, 4263, 3831, 4905, 3346, 625, 4919, 5749, 1521
DATA 13, -15, 6, -13, -12, -19, 67, 50, -11, 3, 100, 6, -1, 69, -81, -23, -5, -23, 47, 76, 1, 92, 25, 50, 27, 0, -108, -63, 17, 37, -176, -90, 13, -51, 24, 103, -10, -33, -7, -176, 6, -8
DATA -204, -222, 7, 6, 18, -193, 5, 44, -84, -19, -9, 49, -7, -21, -24, 3, -56, -426, -7, -22, 61, 95, -8, -69, -80, -30, 16, 19, -2, -9, 6, -14, 75, -36, 10, -8, 14, 9, -2, -2, 26, 65, 72
DATA -86, 5, -1, 1, 19, 39, -18, 13, 45, -53, 70
DATA -1680, 782, 785, -22

