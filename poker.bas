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

DIM profIn(8), profH(19), profCand(19), profTau(19), oppState(3)
DIM profWin(19, 8), profWrec(19, 19), profBgate(19)
DIM profWtau(19, 8), profBtau(19)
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

DIM pfKanLut(3, 8), pfTactIn(5), pfCtxIn(10), pfH1(39), pfOut(3)
DIM pfWT1(39, 5), pfBT1(39)
DIM pfWF(39, 10), pfBF(39)
DIM pfWO(3, 39), pfBO(3)

DIM kanLut(4, 8), postTactIn(10), postCtxIn(13)
DIM postH1(47), postH2(23), postOut(3)
DIM postWT1(47, 10), postBT1(47)
DIM postWF(47, 13), postBF(47)
DIM postWT2(23, 47), postBT2(23)
DIM postWO(3, 23), postBO(3)

DIM momentum AS FLOAT
DIM styleShock, memShock, aiBarrels, prevWetInt, wetInt, wetDelta, isNewHandFlag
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
  FOR wi = 0 TO 8 : FOR wj = 0 TO 19 : READ profWin(wj, wi) : NEXT wj : NEXT wi
  FOR wi = 0 TO 19 : FOR wj = 0 TO 19 : READ profWrec(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ profBgate(wj) : NEXT wj
  FOR wi = 0 TO 8 : FOR wj = 0 TO 19 : READ profWtau(wj, wi) : NEXT wj : NEXT wi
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
  FOR wi = 0 TO 5 : FOR wj = 0 TO 39 : READ pfWT1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 39 : READ pfBT1(wj) : NEXT wj
  FOR wi = 0 TO 10 : FOR wj = 0 TO 39 : READ pfWF(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 39 : READ pfBF(wj) : NEXT wj
  FOR wi = 0 TO 39 : FOR wj = 0 TO 3 : READ pfWO(wj, wi) : NEXT wj : NEXT wi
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

SUB UpdateProfiler(actTypeInt, betToPotInt, facedBetInt)
  LOCAL wi, wj, acc, zt, tau, isAggrInt
  LOCAL vpipB AS FLOAT, pfrB AS FLOAT, foldB AS FLOAT, totalObs AS FLOAT, bayesUnc AS FLOAT
  LOCAL expAggr AS FLOAT, surprise AS FLOAT, betNorm AS FLOAT

  IF actTypeInt >= 80 THEN isAggrInt = NN_SCALE ELSE isAggrInt = 0
  betNorm = (betToPotInt * 2.0) / NN_SCALE

  IF vpipDen > 12.0 THEN vpipNum = vpipNum * 0.875 : vpipDen = vpipDen * 0.875
  IF pfrDen > 12.0 THEN pfrNum = pfrNum * 0.875 : pfrDen = pfrDen * 0.875
  IF foldDen > 12.0 THEN foldNum = foldNum * 0.875 : foldDen = foldDen * 0.875

  IF street = 0 THEN
    vpipDen = vpipDen + 1.0
    IF actTypeInt > 12 THEN vpipNum = vpipNum + 1.0
    pfrDen = pfrDen + 1.0
    IF isAggrInt > 64 THEN pfrNum = pfrNum + 1.0
  ENDIF

  IF facedBetInt > 64 THEN
    foldDen = foldDen + 1.0
    IF actTypeInt < 12 THEN foldNum = foldNum + 1.0
  ENDIF

  vpipB = vpipNum / vpipDen
  pfrB = pfrNum / pfrDen
  foldB = foldNum / foldDen
  totalObs = (vpipDen - 3.0) + (foldDen - 3.0)
  IF totalObs < 0.0 THEN totalObs = 0.0
  bayesUnc = 3.0 / (totalObs + 3.0)

  expAggr = 0.5 * vpipB + 0.5 * pfrB
  IF actTypeInt < 12 THEN
    surprise = ABS(1.0 - foldB)
  ELSEIF isAggrInt > 64 THEN
    surprise = ABS(1.0 - expAggr)
    IF betNorm > 1.3 THEN surprise = surprise + 0.25
  ELSE
    surprise = ABS(0.5 - vpipB) * 0.5
  ENDIF
  IF surprise > 1.0 THEN surprise = 1.0

  profIn(0) = actTypeInt
  profIn(1) = betToPotInt
  profIn(2) = (street * NN_SCALE) \ 3
  profIn(3) = isAggrInt
  profIn(4) = INT(vpipB * NN_SCALE)
  profIn(5) = INT(pfrB * NN_SCALE)
  profIn(6) = INT(foldB * NN_SCALE)
  profIn(7) = INT(bayesUnc * NN_SCALE)
  profIn(8) = INT(surprise * NN_SCALE)

  FOR wj = 0 TO 19
    acc = profBgate(wj)
    FOR wi = 0 TO 8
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
    FOR wi = 0 TO 8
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

    FOR wj = 0 TO 39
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
      FOR wi = 0 TO 39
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

  IF callVal > 0 THEN facedInt = NN_SCALE ELSE facedInt = 0
  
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
        UpdateProfiler 0, 0, facedInt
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
          UpdateProfiler 32, 0, 0
          UpdateMemory 0, 42, 0, 0, 0
          UpdateBrain
        ELSE
          btpInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
          betNormInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot * 2))
          styleShock = MAX(0, oppState(1) - 83)
          UpdateProfiler 51, btpInt, facedInt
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
        UpdateProfiler actCodeInt, btpInt, facedInt
        UpdateMemory 0, actCodeInt, betNormInt, 0, 0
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
  UpdateProfiler 51, sdStrInt, 0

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
DATA 7, 12, 29, 14, -50, -13, 31, 39, -39, -23, 13, -14, -2, 79, 41, 21, 11, -32, 9, 16, -29, -11, -21, 26, -9, 3, 23, 27, -76, -34, 14, -3, -53, 52, 9, 24, -18, -12, -5, -41, 17, -2, -3, -8
DATA 37, -25, -7, 10, 32, -15, 5, -2, 18, 5, -12, 0, 61, -3, 9, 16, -37, -13, 50, 0, -18, -6, 42, 34, -63, 10, 5, 8, -37, 42, 14, 47, -25, 9, -8, 12, 15, -1, 22, 6, -45, 13, -2, -16, -16, 18
DATA -1, 4, 13, 0, 11, 22, 10, -1, -41, 73, -3, -3, 2, 20, 41, -13, 4, -5, 69, 4, 38, 18, -130, -13, 25, 16, -34, -1, -28, -17, -56, 8, -1, 37, 39, 12, -27, -44, -100, 1, -4, -34, 99, -99
DATA -14, 14, 22, -22, 28, -33, 13, 141, -60, -56, 43, 38, 14, 60, 1, -19, 78, -26, 65, 32, -26, 51, 42, 38, -3, 21, -55, 5, -19, 67, 37, 22, -15, 30, -93, -5, -33, -38, -26, 31, 3, 26, -27
DATA -44, -23, 23
DATA 5, -15, -47, -28, -11, 14, 51, 13, -17, -6, 3, -31, -62, -15, 11, 47, 0, 68, -15, 39, -31, 7, -24, 1, -34, -77, -26, -5, 17, -1, -2, 18, 24, 7, 41, -9, 2, 31, -30, 48, -40, 9, 21, 3
DATA -27, -11, -68, 12, 39, -13, -42, 3, -73, 106, 22, -37, -30, -81, -1, 12, -54, -21, -16, 27, -128, -39, 49, -60, -84, -18, -19, -7, -148, -27, -6, 36, -69, -191, -11, 53, 21, -30, 63
DATA 129, -11, 19, 36, -13, -63, -27, -8, -13, -55, -9, -22, 11, 30, -37, 4, 20, 44, -31, -4, -35, 0, -29, 37, -9, -6, 2, 30, 16, 3, 19, -50, 2, -19, -4, -39, 13, 37, -22, -28, 25, 7, 46
DATA -13, -11, -36, 15, -30, -27, 71, -124, 24, -5, -9, 70, 21, 8, 1, -18, 34, -3, 15, -11, 31, -9, -9, -26, 28, -8, 13, 18, 16, -2, 12, -6, 19, 52, 25, 22, -15, -31, -14, -6, 4, -8, -9, 17
DATA -28, -9, 13, -9, -10, -32, -6, 37, 29, 11, -1, 26, -44, -54, -20, 19, 10, -9, 8, 18, 12, -6, -21, -26, 21, 9, 42, -7, 11, 16, 37, -1, -64, -2, -12, 11, 53, 24, 41, 12, -36, 26, 14, 2, 2
DATA 17, 6, 69, 1, 6, 28, 42, -49, 0, 4, -53, -25, 49, 10, -13, 8, -35, -21, 16, 35, -33, 15, -1, -26, -24, -80, 4, 13, -33, -10, -64, 5, -4, -67, -58, -20, -6, 70, -52, -75, -29, -85, 23
DATA 15, 3, 53, 4, 0, -25, 12, -8, -78, 44, 5, -17, -1, 15, -47, 63, 49, -7, -19, 34, -15, -9, -109, 26, -10, 84, 40, -118, -42, 32, 55, 24, -48, 15, 75, 78, 5, -9, 12, 5, -155, -71, 6, -3
DATA -47, 39, -5, -21, -9, -10, -75, -12, -26, 28, -46, -15, -1, -1, 2, -16, -30, 56, 64, -3, -33, -40, 34, 9, 117, 27, -37, -1, 16, 42, -29, -56, -41, 5, -5, 56, 3, -4, -8, 1, -67, -63, -20
DATA -113, -33, 41, -78, -62, -16, 3, 24, 15, -22, 25, -49, 18, -8, 6, -2, 16, 12, -100, -34, -41, -22, -23, -3, 36, -15, -31, 40, 42, 23, 43, 13, 50, 7, 47, 36, -12, 25, -14, -20, -29, 0
DATA 23, -21, -9, -15, 21, 37, 7, -30, 48, 27, 46, 16, 11
DATA 1840, 2438, 354, -3007, 432, 885, -5450, 5085, -1065, -2240, 1496, 4341, 1374, -2616, -4244, 2519, 930, 2775, 326, 6144
DATA -27, -24, 45, 280, 33, -226, -22, 28, 3, 28, -122, 30, 140, -20, 5, 26, -2, 373, -35, -21, -88, -25, 59, 148, -18, -53, -28, -34, -8, -3, -39, -18, 154, -57, 11, -5, -42, 252, -33, 1
DATA -25, -10, -23, 5, -42, -17, 17, 8, -14, -53, -9, -6, -83, 5, -9, -33, -46, 7, -32, -6, -227, 26, 38, 48, 20, -166, 31, -35, 3, -35, -102, -14, -26, 8, -10, -58, -89, 73, 0, 4, -23, 83
DATA 11, 59, 26, -56, 10, -34, -2, -17, 16, -24, -49, -8, 9, -30, -1, 32, -17, -10, -51, -50, -44, 51, -25, 29, -37, -44, -8, -10, -24, -32, -367, -28, -36, 13, -56, -6, -41, 16, -70, -5, 18
DATA -393, -13, 43, 7, -12, 21, 8, 57, -39, 18, 23, 11, 30, 4, 25, -31, -29, 42, -4, -4, -73, 31, -70, 28, 50, 1, -13, -92, 57, -16, -15, 37, 59, -58, -7, -4, -27, -214, 22, -10, -214, -25
DATA 48, -25, 44, -12, -2, 32, 84, 81, -3, 28, 41, -44, -58, -21, -1
DATA -18, 3199, -99, -8031, 1830, -3752, -1514, 1759, -2497, -784, -5566, -390, -1998, 2439, -3007, -3472, 2313, 4172, -2243, 1345
DATA 1, -5, -27, -5, 18, 16, 29, 69, -10, 44, 1, -11, -23, 30, -6, 13, -3, -3, 0, 1, 45, -34, -34, -7, 54, -16, 57, 6, 1, 15, -18, 19, -28, 41, 6, 12, -37, -19, 54, -20, -2, -37, 1, 36, -33
DATA 36, -57, -68, 36, -32, 37, -6, -41, -26, -37, 0, 40, -13, 34, -2, 25, 27, 62, 16, 30, -18, 28, 0, -5, -49, -2, 2, 38, -6, -8, -23, 17, 10, 17, -17
DATA 4434, 3623, 1939, 2320

MemoryNNData:
DATA 75, 25, -5, -37, 4, -31, -7, -36, -18, 48, -11, -12, -51, 28, 44, -6, -45, -72, 25, 37, 31, 35, -1, 15, -16, 5, 7, -2, 32, 77, -46, -9, 92, 3, -23, -27, -20, 2, 26, -7, 26, 10, 18, -19
DATA 10, -64, 44, -85, 44, 41, 9, 5, 46, -31, -25, 2, 29, 31, -14, -3, 22, 11, -6, -34, 17, 16, -20, -27, -17, -16, 5, 10, -45, -36, 17, -6, -11, 16, 9, 16, 77, 16, 6, -37, 1, 23, -6, -9, 5
DATA 2, -33, -2, 9, 23, -1, -6, 12, -4, 8, -14, 81, 25, 7, -5, -16, -67, 5, -46, -17, 8, 17, 10, 8, 23, -10, -8, 16, -24, 33, -18, 5, -4, 43, -11, -37, -21, 90, -38, -74, 37, 14, 1, 41, -9
DATA -108, -7, -35, 75, -20, -38, 61, -10, -55, -4, 1, 5, 0, -31, -44, -6, -16, 0, -9, 11, 4, -15, 45, 16, 2, 13, 42, 38, -41, 26, 18, 14, -17, 13, 10, -14, 7, -48, -6, -57, -12, -43, -15
DATA -39, -26, -9, 91, -19, 1, -134, 5, -116, -7, 56, -7, 4, -62, 0, -3, 9, -64, -52, 22, -5, -21, 24, -124, -11, 0, 138, 4, -14, -6, -173, -199, 4, 59, 0, 0, 5, -3, 27, -22, -2, -12, 43, 2
DATA 20, -4, -17, -2, 24, 1, -13, -19, 1, -5, 18, -4, -22, 3, 36, 1, 5, -41, 6
DATA 17, -8, -4, 3, -11, -8, 17, 24, -3, -19, -14, -15, -7, 7, -6, 0, -53, 7, 19, -9, 7, 7, -4, -34, 9, 30, -3, 12, 8, 14, 27, 14, 10, 5, -2, 12, -24, -14, -30, 19, 24, 16, -34, -47, 10, 2
DATA -1, 17, 5, 1, 5, 16, 11, -17, -28, -8, 18, 43, 1, 47, -1, 4, 10, 23, 52, -31, 2, -2, -40, -38, 8, 10, -19, -1, -7, -13, 14, 12, -31, 9, 39, -51, -8, -33, -18, -9, 32, -14, 16, 13, -23
DATA -27, -26, 14, -10, -14, -17, -11, -2, -25, 16, 29, 5, -21, -18, 7, -29, -9, -12, 8, 2, -57, 20, 21, 1, 23, 18, 6, -81, -33, -9, -40, 0, -20, 3, -22, 23, 21, 34, 9, 0, 21, -9, 8, -1, -15
DATA -22, 31, 28, -50, 113, 3, 339, -301, 31, -8, 49, 12, -22, -40, 149, 90, -33, -7, 46, -195, 74, -20, 91, 18, -15, -3, 2, 2, 9, -2, 31, -10, -18, 11, 4, 9, -9, 23, 9, -16, 19, 2, 19, 30
DATA -29, 7, 43, 10, 7, 22, 9, -12, 20, 11, 12, 17, 4, -112, 5, -39, -31, -29, 3, -91, 25, 17, -14, -20, -1, -15, 3, -8, -26, 6, 12, 29, -11, 17, -19, -24, 18, -3, -23, 19, 46, -65, -36, -24
DATA 29, -63, 5, -4, 31, 21, 9, 16, 41, 13, 21, -103, -24, -28, 24, -26, -14, 48, -34, 14, -40, 35, 1, 22, -29, -16, -27, 21, -10, 33, -65, -23, -29, 39, -41, 39, -19, 4, -16, -17, 1, -8, 17
DATA 31, -40, -17, -27, -12, 4, -3, 10, -36, 28, 50, -29, -11, 43, -6, -28, -40, 8, 1, -48, -24, 21, 28, -5, 21, 7, 48, 3, 4, 5, -41, 34, -24, 26, 23, -17, -18, -18, -10, 37, 23, -23, -14
DATA 12, 31, -5, 13, 7, 10, 18, 2, -21, 18, 0, 16, -28, -24, 12, -39, -19, 3, -40, -14, 25, 7, -25, -11, 5, 5, -22, 15, 30, -41, 70, 14, 5, -4, 30, -7, -45, -50, -25, 13, -22, -29, 11, 6, 62
DATA 18, 17, 12, 26, -73, 9, -45, 4, -37, 26, -79, 60, 21, 22, -11, -16, -18, 23, 19, 22, -4, 39, -10, -12, -3, 23, 42, -95, 31, -3, 27, -60, -13, -59, 11, -4, -42, 21, 33, -5, -36, 0, 58
DATA 27, -4
DATA 9148, 516, -3655, -3647, 4685, 7188, 1438, -1122, 2636, -7747, -3252, 1912, -3641, -2407, 5453, -3148, -1917, -609, -984, 961
DATA 14, 165, -39, 17, -6, -108, -20, -39, 11, 90, -2, 45, -34, -47, -40, -50, 41, -29, 2, -7, 54, 34, 96, -18, 22, -23, 11, -13, 48, -62, 3, 52, -72, 56, 105, -1, -71, 17, -14, 8, 42, 186
DATA 88, -9, 66, 7, -11, -43, 84, -60, -29, -18, -47, 43, 89, 15, -79, -9, -72, 52, -2, -68, 8, 26, -46, -153, -52, -20, -63, -280, -7, -2, -71, -10, -83, -6, -52, -47, -43, -44, 12, -56, 11
DATA -25, -32, -141, -5, 6, -14, 12, 1, -59, -1, -1, -2, -15, -30, 3, -145, -41, 78, -48, -14, -52, -9, -38, -26, 14, 29, -172, 35, 9, -35, 0, 24, -10, -18, 12, -52, -10, 47, 73, 175, 14
DATA -26, -93, 18, -69, 67, 90, -18, 35, 64, -46, -95, 15, -66, -1, -93, -56, 17, -97, -46, 5, -29, 111, 17, 15, 95, 40, -19, 2, 23, -29, -41, -42, -48, -11, 72, -19, 31, 258, 36, -13, -46
DATA 79, 181, 38, -2, 502, -1, 13, 162, 9, 176, 41, -38, 45, 91, -26, -17, 13, -49, -21, -2, -92, 12, -93, -24, 17, 10, -4, 6, 11, -5, -19, -52, 1, -264, -51, 7, -30, -37, -69, -14, -204, 9
DATA 94, -23, 11, 45, 1, 2, 0, -4, 26, 46, 1, 62, -45, 20, -75, 12, 30, 16, -40, -18, 2, -44, -74, -9, -40, -10, 1, -5, -17, -44, 0, -26, 18
DATA 5455, -11821, 1451, -3019, 3625, 2726, 10442, 5010, -4411, 23624, -1746, -3056, 14360, 2043, 2994, -1839, -5807, 3463, -2783, 5798
DATA 17, -1, 30, 44, 55, 40, 48, 0, 73, -28, -51, 0, -21, 3, 18, -18, 28, 83, 16, 0, -32, 22, 64, 0, 91, 8, -43, 0, -82, -14, -50, 0, -36, -34, -24, 0, 26, 74, 19, 0, 31, -15, -14, -20, -43
DATA 49, -99, 0, 9, -74, 6, 0, -33, -64, -19, 0, -52, 15, -10, 0, -12, 3, 9, -33, 13, -35, 38, 39, -5, -121, 40, 0, -14, 47, -69, 0, -8, -53, 70, 0
DATA 559, 3744, 4711, 2603

BrainNNData:
DATA -41, -12, -7, -51, 34, -48, 19, -25, -28, 12, 16, 19, 17, 33, -7, 8, 30, -37, 53, 16, 61, -3, 30, -35, -11, 18, 60, -14, -26, -40, 37, 9, 6, 33, -35, 46, -3, -2, 25, -18, 14, 48, 1, -14
DATA 21, 52, 11, -3, -26, -7, 39, -7, -1, 3, -13, -73, 14, 21, 52, 35, 16, -29, 8, -13, -9, -71, -4, 15, -33, -71, 11, 8, 6, 9, 50, 29, -19, -7, -10, 24, 57, -7, 10, -1, -28, 5, 16, 20, -3
DATA -10, -19, -6, 41, -30, 23, 16, 68, -6, -4, -18, -30, -5, 45, 37, -12, 12, 32, 36, -32, 64, 75, 3, 30, -1, 0, 23, -17, 2, 2, -24, -8, -2, 41, 17, 10, -9, -3, 0, 11, -48, 51, 1, 3, 15
DATA -29, -9, -16, 2, 24, -4, -27, 14, 28, 33, -42, -2, 14, 35, -28, 36, 17, -33, -10, 19, -14, 38, 0, -19, 14, -38, -1, 22, 5, 3, -25, -25, 40, 16, 22, -11, 3, 9, -9, -4, 19, 7, -24, -8, 0
DATA -53, 1, -31, 0, 27, -2, -29, 21, -5, -11, 1, -1, 16, 47, -4, -4, -1, -3, -30, -2, 35, -10, -17, 16, -2, -11, -29, -8, -4, -29, -43, 2, 6, -58, -28, 4, 48, 30, -6, -18, 0, -69, 4, -8, -1
DATA 26, -16, 25, -8, 8, -14, -22, 50, 15, -18, -90, -33, -12, -3, 26, -7, 8, 17, -19, -8, 27, -70, 56, -6, -34, -9, -14, 30, 16, -69, 3, 14, 46, 1, -21, 0, -10, -21, 1, 14, -1, -8, 0, 27
DATA -1, -47, 55, -26, 2, -2, -6, 21, 0, -3, -7, 1, -48, -85, 7, 8, -23, 2, 14, 0, -1, -38, 1, 8, -1, -54, 1, 28, 4, -18, 27, -3, 2, -2, -1, -35, -18, -1, -73, 0, -28, 50, 0, 0, -2, 0, 2, 0
DATA -2, -5, 0, 10, 0, 3, 0, 8, 0, 0, -4, 1, -1, 0, 0, 15, -27, 0, 3, -1, -7, 33, 13, 40, 5, 11, -2, 23, -5, 136, 12, 7, -64, -61, -31, -16, -39, -4, 0, -44, -18, 29, 6, -22, 40, 88, 16, -28
DATA -47, -47, 23, 2, 21, 31, -34, 1, 29, 10, 23, -26, 3, -41, 65, 11, 31, -10, 39, 15, 31, -6, 2, -28, 47, 38, -1, -18, -13, 56, -5, -1, -8, -27, -29, -23, 0, 132, -38, -50, -29, -32, 38
DATA -12, -35, -19, 7, -73, 33, -32, 6, 10, -8, 55, -2, -8, 64, 26, -18, -11, -2, -11, -51, 9, -61, 113, -12, 14, -56, 14, 22, -25, 40, -4, 18, -83, -14, -27, -32, -13, -52, 136, 27, 17, -58
DATA -50, -49, -19, -41, -14, 46, -15, 34, -19, 15, -25, 18, -64, 33, -12, -40, 3, 11, -12, -29, 12, -41, 2, -43, -24, -17, 6, 17, -36, -19, -32, 22, -26, -8, 21, 24, -6, -47, -1, -28, -66
DATA 50, 12, 7, 22, -49, -6, -9, -3, 27, 12, -33, -26, 13, 16
DATA 2, -12, -23, -2, 3, -3, -12, -10, -4, -15, -30, 20, 21, 29, -24, 24, -1, 23, -25, -4, 45, 14, 17, 31, 1, 4, 31, -8, -44, -10, -10, 7, 29, -29, -11, 9, -22, -22, -24, -25, -29, 24, -28
DATA -7, 48, 35, -13, 17, -6, -8, 8, 31, 2, 16, -14, 32, -9, 4, 5, -15, 24, -21, -3, 21, -10, -27, 9, -38, -18, -11, -14, -35, 32, -12, 37, -10, -13, 10, 3, 16, 31, -4, -15, 2, -17, -14, -6
DATA -27, 38, 0, -13, 37, -4, 10, 23, -16, 17, -23, -3, -23, 8, -2, 2, 47, 0, -18, -1, -18, -35, 3, -21, 38, -37, -40, -1, 1, -19, 16, 17, 19, 12, -56, 6, -27, 8, -20, -7, -18, 8, -17, -12
DATA -4, -5, 19, -22, -20, -6, -2, -13, 30, -26, 5, 30, 17, -6, 23, -11, 10, 10, 25, 7, -26, 11, -28, 12, -2, 25, 15, -11, 4, 22, -27, 20, 8, -33, 19, -13, 37, 8, 45, -11, -5, -13, 61, 18, 5
DATA 32, -59, -22, 10, 29, -41, -3, -10, -9, 41, -2, 16, -6, -5, -13, 10, 11, -16, 19, -49, -23, 17, -6, 6, -24, 25, 1, -16, -25, 0, 4, 33, 7, -7, -11, 18, 7, -14, 41, -7, -4, 11, 31, -51
DATA -25, 4, -18, 17, 15, 3, 16, 0, 15, -5, 57, -10, -80, 37, 14, 2, 27, 56, -13, -31, -14, -21, 38, 6, -24, 63, -9, -21, 10, -23, 21, 3, 133, 325, -5, -2, 41, 1, 144, -25, -70, -19, 23, 28
DATA 39, 111, -2, 13, 15, 28, 164, 1, 55, -21, 16, 24, 6, -4, -20, -56, -21, -45, -24, -42, 11, -1, 10, -6, 84, -11, 2, -6, -18, -55, 3, -32, 2, -14, 15, -21, 29, 19, 16, -8, 23, 13, -20, 0
DATA -9, 33, 3, 0, -1, 14, 13, 1, 6, -18, -7, 15, -8, 9, -46, -23, 7, -24, -14, -5, 10, -15, 1, -3, -32, 21, -15, -16, -9, -15, 20, 5, 6, 10, 1, -10, 17, -16, 4, -11, -25, 28, -40, 1, 0, 17
DATA 4, -24, 11, -6, 37, -11, 2, -39, -12, 11, -2, 30, -18, 4, -15, -34, 0, 16, -11, -4, -10, -9, 2, 3, -12, 12, -33, -4, 11, -41, -14, -35, 20, -6, 27, 27, -8, 10, 2, -21, 25, 16, -2, 0, -2
DATA 2, -11, -7, 5, 22, 3, -7, 0, -15, 0, 2, 8, 7, 2, -5, 2, 6, -30, 1, -1, 4, -10, -9, 13, 0, -8, -6, -6, -2, -6, 17, 5, 12, 13, 14, -4, -27, -9, 1, 38, 4, 7, 7, -32, -19, 18, -11, -22, -27
DATA 2, 11, -29, 30, 9, 6, -7, -9, -3, -16, 16, -18, 31, -23, -4, -5, 6, 14, 4, 14, -21, 3, 3, 14, -34, -18, -4, -10, -12, 9, 14, 10, 0, 24, -20, -1, -49, -22, 20, -19, -4, 31, -15, -18, 7
DATA -34, 7, 24, 34, 19, -11, -44, -25, 14, -8, -16, 6, -45, -12, 5, 12, 28, -2, 6, 0, -20, -19, 8, 2, -26, 15, -53, 23, -10, 20, 24, 16, 0, -15, -2, 17, 12, -16, -3, -14, 12, -5, -27, 36
DATA 12, 1, 0, 30, 43, 12, -25, -11, 5, -12, 21, 15, -4, -11, -33, -27, -6, -17, -27, -25, 16, -25, 3, 20, 43, 15, 17, -9, 5, 20, -12, -18, -38, 10, -4, 11, 12, 7, 23, 2, 43, 16, -30, 17, 28
DATA -10, 17, 10, -6, -28, 2, 2, -44, -22, 17, -13, 7, -10, 36, 22, -17, -7, -2, -18, 7, 21, -29, -22, 1, 0, -11, -19, -22, 19, -3, -20, -2, -15, -10, -35, -8, -28, -26, 34, -18, 36, 5, -2
DATA -47, 28, -10, -16, 0, 16, -35, -3, -47, -14, 0, 28, -1, 3, -34, 19, 21, -54, 5, 29, 7, -16, 15, -8, -7, -4, 5, -17, -23, 16, -5, 21, -28, -8, 4, 18, 22, 23, -8, -21, -15, 4, -9, -8, -42
DATA 1, -16, -25, 3, 23, -13, 13, 5, 20, -6, -7, 7, 8, 12, -28, 0, 10, -19, 13, 18, -17, -3, -17, -4, -11, 1, 17, 22, -4, -32, -14, -144, 17, 15, 24, 27, 27, 14, 66, 86, -2, -35, 26, -6, -6
DATA -12, 33, 32, 17, 34, -10, 9, -1, -33, -24, -11, -24, 39, -39, -71, -36, -10, -6, 50, -23, -10, -17, -5, -19, -13, 0, 24, 8, -32, 8, -27, -31, -49, -15, -10, -16, -31, -19, 6, -20, 55
DATA -38, -4, -7, 26, 30, -4, -26, 14, 17, 138, -8, -9, 3, -44, 7, 33, -5, 26, 27, -16, 26, -24, 11, 15, -18, 21, -24, 29
DATA -3659, -1768, 2183, 3746, 1232, 3906, -792, -1398, 28, -1593, 3131, -2784, 3884, -2088, -812, -3044, 399, 572, 4189, 3460, -844, 2677, 2393, -487, -1287, -695, -1344, 1630
DATA 3, 24, -24, -4, -40, -8, -26, -3, -84, 303, 28, 21, -20, -29, 252, -55, -6, 17, 11, 11, 8, -17, -11, -183, -12, 11, -29, -10, -2, -7, -110, 0, -39, -11, -49, -15, -149, 56, 10, 33, -6
DATA -40, 163, -69, 6, -36, 7, -2, 3, -2, -7, -55, -29, 4, -1, 20, -55, 27, -20, -12, -41, 4, 29, 10, -219, 20, 55, -49, 7, -22, 145, -50, 20, 7, -9, 7, -19, 6, 3, -190, -6, -11, 6, -5, -12
DATA -24, -10, 7, -49, -20, -47, 25, 85, -81, 45, -53, 5, -74, -8, -72, -3, 24, 34, 27, -17, -20, 12, -239, -8, 5, -28, -75, -8, 42, -76, 4, -55, -9, 16, 11, -15, 14, 44, -10, 7, -40, 149
DATA -50, -23, -37, 3, -9, -22, 2, 5, -97, -32, 7, -16, -12, -24, 29, -100, -13, -139, -5, -5, 1, -99, -15, -5, 7, -15, -39, 404, -89, 2, 32, 1, -49, 21, -5, 1, -134, -59, -1, 26, 8, -4, -28
DATA -69, 2, 2, 0, -53, 0, 99, -4, 35, -4, -8, -49, 189, 5, -2, -6, 2, -6, 2, 16, 0, -164, -4, 3, 0, -3, -10, 39, -123, -10, -3, 0, -33, -11, -106, -34, 105, -9, -24, -10, 327, -64, 1, -41
DATA 9, 9, 11, 23, -18, -83, 43, 17, 53, 0, 17, 34, -55, 9, -62, -14, -19, -30, 327, -21, -373, 3, -6, -81, 287, -57, -6, -15, 2, -6, -14, -126, -26, -63, 32, -4, 3, 25, 5, -14, -56, 1, -69
DATA -11, -27, -2, -76, -4, 20, -33, -1, -56, 164, -61, 10, -16, -2, 5, 6, 9, -1, -237, -33, -7, 5, 10, 50, -5, -64, 0, -42, 0, 1, 1, -149, 18, 9, -10, 5, 17, -23, -26, 5, -13, -15, -1, 4, 8
DATA 0, 37, 2, 0, -5, 5, 28, 5, -106, -1, 41, 0, -7, 0, 98, -2, 7, -6, -1, -45, 103, 56, 0, 6, 0, 0, 0, 0, 0, -102, 1, -1, 1, 0, 9, -31, 345, -11, 85, 184, 81, 46, 202, -7, -26, -66, -7, 5
DATA -53, 6, 76, 8, -5, -14, 31, -2, -20, -43, 7, 266, -24, 401, 14, -23, 29, 41, 1, 23, 27, -23, -209, -1, 112, 9, -13, 37, -75, -20, 4, 9, 23, 8, -18, -8, 4, 59, 17, 18, -10, -23, -3, -24
DATA 403, -6, 70, 187, 42, -36, 185, -37, 12, 7, 0, 15, -81, -1, 43, 28, 44, 20, 28, 21, 22, 23, 39, 299, -24, 378, -35, 11, 321, 12, 66, 222, 91, 7, 210, 7, 41, -23, 25, 33, -77, 0, 58, -25
DATA -21, 7, 22, -26, 21, 13, 26, 274, -18, 384, 43, 3, 5, -22, 4, -30, 11, 11, -182, 11, 88, -7, 7, 29, -98, -75, -16, 23, -1, 13, -13, -7, -1, 70, 4, -50, -34, 10, -33, 32, 15, -27, -13, 1
DATA -24, 9, -175, -3, 44, -9, 5, 9, -90, -70, 6, -11, -25, -21, 31, 10, 0, 90, 23, 26, 37, 15
DATA -1918, 696, -4368, 1588, -817, 1405, 288, 923, -5620, -4117, 17595, -1383, 1371, -7678, 27303, -7204, 1594, -634, -2140, -309, 193, 10033, 6532, -16900, -1196, 6021, -3610, -1640
DATA 31, 17, -16, -9, -17, 11, 8, 15, 2, 26, 23, -5, -12, 42, 34, -27, 24, 2, -17, 40, -1, 3, -1, 16, 17, 3, 11, 42, -6, 48, 25, 11, 30, -52, 18, -26, 16, 0, -33, 70, 10, 18, 33, -57, 6, -21
DATA -33, -27, -2, -16, -1, -3, -41, 4, -4, 2, -8, -9, 30, -11, 3, -16, 14, 7, 80, -7, -19, 5, 28, -65, 33, 32, 2, 16, 25, -27, 51, -25, -5, 24, 2, 34, -11, -9, -7, -72, 2, 0, 9, 1, -9, -41
DATA 53, -24, 18, -19, 23, -18, 36, 11, -24, 43, 36, 52, 0, -9, 22, 10, 57, 53, -23, 12, 26, 8, 29, 10, -2, 4, 8, 38, 19, -6, -15, 39, -22, -42, 10, 26, 5, 8, 58, 0, -23, 49, 41, 24, -39, 2
DATA -6, 38, -14, 39, 22, 37, 3, -14, -19, 32, -13, 28, -70, -4, -19, -9, 4, -6, -30, 16, -40, -7, 10, -41, 14, 2, -34, -28, 19, 2
DATA 1369, 3428, 2713, 2415, 1472, 2088

PreflopNNData:
DATA 0, 0, 0, 0, 38, 79, 128, 128, 128, 0, 0, 0, 40, 79, 89, 94, 128, 128, 0, 0, 37, 128, 128, 128, 128, 128, 128, 0, 0, 0, 0, 0, 37, 128, 128, 128
DATA -273, -23, -309, -65, -77, -43, -571, -179, -9, -522, 554, -64, -457, 107, -105, -61, 131, 495, 112, 80, 98, -51, -110, 133, -42, 80, -544, 73, -2, -167, -106, -48, -61, 125, -744, -70
DATA 6, -102, 175, 242, -2, -30, 1, -1, -3, -22, 3, 0, 16, 1, -4, -7, -2, -1, 15, -5, -6, 0, -4, 3, 11, -16, -1, -6, -23, 0, -9, 10, 36, 8, -4, -3, 17, 4, 2, 0, -9, 3, 12, 4, 53, 5, 26, 65
DATA 15, 7, 25, 75, -17, 41, -2, 78, 6, -505, -23, 57, 11, 331, 115, -114, 31, -164, 211, -4, -42, 81, -51, 70, 47, 52, 69, 26, 5, 92, -125, 65, 6, 188, 39, -2, 2, 45, -16, 2, 3, -25, -18
DATA -12, -6, 0, -5, 24, 1, -65, -14, 33, 54, 0, 9, 33, -92, 68, 24, -30, 101, -5, 56, -19, -64, 3, -20, 72, -107, -9, 53, 2, 78, -3, 25, 2, 58, 35, -48, -310, -449, -15, -44, -24, 6, 42, 77
DATA 2, 78, 124, -4, -595, 79, -76, -71, 129, 113, 112, 31, -56, 103, 87, 125, -20, -129, -37, -221, 119, 8, -108, 126, -339, 128, -156, 38, 93, 0, 0, 0, 0, -1, -2, 1, 0, 56, 0, -1, -1, -1
DATA -1, 0, -1, 1, -2, -1, 1, 0, 0, -1, 0, 0, -1, 1, -1, 0, 0, -1, 0, 0, 0, 2, 0, 0, -1, 0, 0
DATA 1546, -676, 15671, -79, 9794, -1131, 15124, 7710, 2636, 3155, -11909, -3309, 526, -12230, 7089, -1987, -4811, 8220, -10771, 11802, -10019, 2468, -8572, 10709, -9269, -7515, -5835, -5770
DATA -34, 9826, 19989, -14672, 8723, -3651, -5329, -54, -16188, -8014, -18466, -14926
DATA 382, 16, 289, -321, -62, 15, 721, 275, -50, 549, 726, 213, 534, 435, -4, -204, 3, 292, -101, 110, 241, 342, 471, 171, 188, 301, 581, -170, -6, 269, 562, 378, -3, -439, 570, -227, 429
DATA 132, 461, 419, 362, 592, 398, 330, 6, -25, 654, 316, -323, 528, 686, 497, 654, 28, 526, 234, -459, 518, 147, 79, -343, 664, 613, -286, 554, 280, 771, -143, -185, 313, 753, 798, -29, -48
DATA 549, 295, 876, 466, 35, 12, 229, -73, 340, 167, 2, -34, 766, 280, 38, 529, 755, 12, 446, 631, -32, 384, 32, 199, 419, 198, 393, 124, 234, 324, -6, 46, 507, 71, 340, 293, 422, 9, 5, 439
DATA 463, -32, 205, 273, 554, 543, -85, -5, 159, 136, 690, -5, 611, -97, -74, 229, 737, -109, 488, 474, 121, 358, 10, 433, 300, 555, 177, 523, 86, 420, 258, 63, 675, 152, -173, -154, 514
DATA 243, -16, 322, 469, 131, 385, 298, 447, 461, 245, 47, 333, 159, -2, -11, 695, 283, -18, 497, 705, 106, 491, 502, 130, 300, -2, 314, 228, 246, 239, 246, 365, 229, 222, 191, 556, 27, 85
DATA 257, 524, 394, 0, 141, 434, 67, 417, 308, 454, 427, 411, 374, 555, 568, -22, 13, 854, 380, -82, 572, 561, 371, 585, 308, 484, 547, -403, 317, 680, -65, -85, 426, 572, -164, 369, -29
DATA 557, 262, 175, 525, 705, 551, -8, 412, 454, 372, 614, 573, -71, -85, 251, -24, 331, 199, 2, -11, 720, 293, 6, 516, 698, 97, 502, 521, 98, 353, -2, 284, 318, 288, 290, 333, 375, 286, 217
DATA 137, 614, 49, 137, 219, 490, 401, 2, 300, 458, 149, 415, 327, 457, 437, 268, 28, 339, 242, 4, 16, 686, 260, 1, 508, 761, 95, 484, 503, 176, 371, 0, 278, 305, 213, 289, 264, 338, 195
DATA 217, 171, 571, 69, 137, 296, 508, 364, 1, 269, 443, 111, 441, 349, 463, 443, 423, 511, 512, 683, -70, -14, 714, 434, -202, 562, 608, 460, 647, 145, 585, 666, -486, 369, 547, -76, -260
DATA 493, 609, -396, 572, 126, 644, 191, 30, 559, 799, 828, -6, 430, 478, 593, 852, 691, -49, -104, 251, 42, 329, 121, 45, 6, 722, 252, -68, 556, 755, 91, 519, 477, 89, 317, 7, 280, 215, 350
DATA 202, 402, 296, 279, 241, 178, 562, 15, 45, 202, 572, 388, -4, 202, 489, 91, 419, 353, 446, 516, 246, 23, 278, 287, 7, -16, 693, 287, -8, 540, 753, 77, 488, 492, 65, 415, -1, 255, 295
DATA 271, 285, 321, 297, 170, 259, 78, 585, 68, 99, 321, 519, 412, 1, 260, 450, 234, 476, 418, 476, 476
DATA 48388, 16124, 56329, 43058, 17158, 14467, 108453, 52795, 16452, 84001, 111114, 25361, 79735, 81813, 33133, 62587, 24484, 51545, 51799, 49314, 51477, 55524, 61022, 49476, 41697, 38279
DATA 92658, 24617, 25570, 47550, 81288, 63881, 26281, 43909, 77284, 36777, 70518, 64539, 76458, 76070
DATA 1, -14, -116, -222, 5, -356, 81, -29, 0, -19, -5, -273, -12, 16, 91, -325, -9, 2, 127, 595, -3, -15, 16, 11, 2, 55, 17, -478, 7, 3, -91, -387, 26, 35, 17, -19, 3, 28, -76, -285, 0, -29
DATA 77, 637, 0, -234, -284, -106, 0, -81, -76, -221, 1, 379, -808, 337, -1, -70, 436, 69, -2, -16, 256, -228, -2, 575, 36, 176, 2, -19, -26, 161, -2, -27, 234, -110, 3, 20, 109, 383, 0, 446
DATA -62, 567, 3, -48, -272, 101, -5, -43, -523, -202, -9, 315, 55, 248, -7, -425, -26, -31, 1, -30, -113, 240, -6, -388, 125, -194, 4, 122, 192, 7, -2, -132, -101, -135, -3, -17, -13, -284
DATA 1, -157, -131, -291, -7, -403, 21, 331, -3, 182, 126, -127, 0, 7, 138, -132, 3, -48, 284, -212, 8, 95, 112, -477, 4, -367, 359, 369, 9, 89, 54, -316, 1, 295, 255, 635, -2, 116, 158, 637
DATA 153, -52, 694, 14913

PostflopNNData:
DATA 0, 0, 1, 3, 4, 7, 119, 128, 128, 0, 0, 1, 6, 11, 15, 19, 22, 26, 13, 13, 14, 21, 26, 27, 27, 28, 30, 0, 0, 17, 51, 87, 123, 128, 128, 128, 28, 55, 67, 66, 66, 66, 66, 66, 66
DATA 113, -102, -25, 61, 274, -72, 70, 16, -7, 22, 6, -31, -484, 13, 87, -101, -335, -3, 53, 10, -392, -64, -57, -64, -52, -51, -9, -23, 50, -572, -52, 50, 114, 65, -100, 43, -27, 23, -15
DATA 47, 9, -35, -10, -20, 110, 73, -96, 62, -57, -2, -12, 4, 4, 1, -10, -1, -39, 7, 36, 10, -9, -36, 28, 21, -153, 18, -103, 55, -17, 2, -6, 26, -44, -12, -12, -39, -2, 13, 1, 14, 8, 24, -8
DATA 36, 28, 7, 47, -36, 3, -56, 6, -3, -2, 50, -32, 14, 24, -6, -5, -32, 1, -9, 27, -22, 10, -10, -46, 7, 1, -5, -11, 7, -8, -18, 8, -5, 3, 0, 9, 11, -24, -10, -4, -3, 7, 0, 10, 2, 0, -8, 5
DATA -19, -223, -17, -24, 7, -1, -12, 32, -9, 6, 29, -1, -15, -3, 1, 6, -16, -12, 3, 49, -111, -73, 25, -37, -9, 0, 98, 18, 65, -9, -24, -4, -109, 6, 0, -3, 8, 52, -27, 46, -49, 8, 0, -12
DATA 34, 1, 0, -9, 24, -160, -18, 17, -2, 2, 45, -124, -10, -4, 49, 1, -39, -47, 84, 7, -5, 0, -12, 2, 89, -51, 80, 76, 18, 4, -39, 7, 31, -16, 15, -9, 23, -22, -2, 11, -14, -4, -20, 50, 20
DATA -10, -7, 38, -114, 1, -11, -8, -22, 60, -70, 22, 9, -470, 0, -70, -1, 26, 34, 61, -14, -31, -508, 70, -19, 23, -66, 0, 33, 103, 48, 108, 13, 1, 72, 5, 258, 2, -1, 204, -26, 16, -3, -9
DATA -88, -107, 26, 80, 357, -33, -1, 57, 5, -44, 303, -111, 175, 3, -35, -15, 7, 2, -59, 65, -42, 15, -3, -311, 15, 0, 0, -90, -14, 42, 9, -2, -3, 9, 20, -39, -28, -14, -29, -11, -7, 13
DATA -15, -15, -95, 20, 0, -3, 35, -10, -2, -8, 21, -50, 0, -13, 4, -1, -1, 4, -19, -56, 0, 24, -45, 0, 2, -13, -26, -60, 15, 4, 2, -1, 0, 0, -2, 0, -1, -1, 6, -1, -1, 2, -2, 0, -5, 0, 1, -1
DATA -6, -5, -7, 1, 0, 0, 0, 1, 0, 1, 1, -9, 0, 0, -1, 0, 0, 0, 2, 1, 1, 16, -64, 0, 1, 1, 0, 2, 1, -1, 0, 7, 0, 2, -12, -1, -4, 10, -52, -5, -11, 1, -28, 0, 18, -15, -1, 0, 3, 16, -60, -4
DATA 0, -2, 1, 14, 4, 33, -25, 2, 0, 9, 12, 0, -1, 6, 8, -332, -58, 5, 5, -7, 16, -354, 3, 9, 1, -9, 4, -1, 0, 0, 5, 0, 0, -3, 0, 1, 2, 6, 4, 0, 12, 0, -8, 0, -1, -1, 1, -1, 0, 0, -2, 0, 0
DATA -1, 5, -1, 0, -2, -1, 0, 0, -1, -8, -1, 0, -5, -1, 0, -2, -1, 8, 0, -5, 0, 0, -5, 0, 0, -2, -1, -2, -7, 0, 1, -3, 7, 3, 0, -8, -1, -5, -1, -1, -10, -1, 0, -2, 0, -1, -1, 5, 8, 13, 1, 0
DATA 0, 0, 0, 28, -37, 13, -1, 0, 23, 1, 0, -1, -4, 0, -1, 0, -1, 0
DATA 3373, 7545, 5776, 5917, 3223, 11287, 2665, 1541, 5953, 1121, 5591, 9448, 1754, 2576, 2277, 4455, 1929, 4566, 2471, 5835, 3709, 8518, 7237, 4074, 5409, 10053, 4909, 5913, 3752, 1357
DATA 6129, 2603, -92, 5130, 4050, 4594, 7759, 5641, 5986, 2881, 6501, 4594, 9459, 3660, 7199, -1342, 8928, 3217
DATA -1, 24, -113, 8, 88, 80, -16, 3, -11, 1, 8, 14, 201, -13, -3, -23, -18, 46, -89, -11, 45, 102, 9, 0, 0, 148, -111, -159, -50, 106, 3, -3, 1, 34, 5, 4, 135, 231, -38, -10, 1851, 29, 515
DATA -13, 15, -3, 14, -64, 3, 34, 58, 9, 24, 96, -15, -8, 6, 10, -6, 17, 342, -21, 1, 10, 0, -164, -5, -8, 43, -3, 19, 14, -29, 60, -315, -166, 201, 148, 31, 133, 0, 33, 8, 20, 282, 134, -51
DATA -8, 1871, 8, 586, 11, 29, 21, 4, 88, -33, -165, -177, 77, -52, -9, -8, 2, -24, -49, 27, 63, 357, -18, -5, -61, -8, -167, -155, 6, 11, -6, -47, 2, -10, 131, -145, -34, 89, 163, 22, -1
DATA -1, 72, -19, -33, 302, 15, -104, 1, 1841, -22, -156, 79, -13, 4, -63, 49, 0, 87, 101, -1, 55, 106, -1, 2, 2, 2, -1, 6, 327, -1, 3, -1, 9, -66, -1, -4, 40, 52, 6, 3, -1, 21, -69, -48, 19
DATA 189, 4, 116, 0, 47, 2, 0, 197, 152, -50, -6, 1855, 0, 149, 4, 38, -1, 1, 15, -2, 42, 169, 3, 78, 116, 3, 5, 2, -5, -10, 8, 320, -5, 1, -6, 15, -54, -27, -8, 53, 4, 16, 10, 2, 106, -60
DATA -99, -20, 212, 6, 133, 0, 86, 1, -1, 144, 121, -16, -5, 1826, -2, 201, 16, 38, 1, 1, 19, -2, 112, 497, -1, 1, 77, -3, 0, 6, 2, 0, 8, 405, -10, 5, 2, -18, 21, 22, 6, 16, 10, 9, 21, 1, 25
DATA -55, 35, 114, 219, -4, 217, 0, 8, -4, -6, 281, 57, -3, -1, 1831, -12, 267, 23, 87, 0, -12, 53, -3, 58, 11, 1, 87, 46, 0, -2, 4, 2, -6, 6, 370, -8, 4, -3, 4, -38, 6, -5, 37, 52, 19, 7, 1
DATA 86, -84, -81, 128, 184, 13, 177, 0, 10, 3, 5, 227, 155, -26, -9, 1861, -5, 222, 3, 107, 3, 0, 39, 22, -114, 264, -39, -10, -75, 40, 1, -52, -37, -28, -83, 718, 2, 12, 27, 95, 57, 59, 4
DATA 42, 2, -13, 13, 17, 137, -96, -223, -18, 311, 39, 93, 0, -11, 1, -6, -11, 169, -13, 24, 1892, -19, 515, -10, 4, -5, 1, 55, -7, 1, 305, -14, 14, -7, -18, -16, -14, 33, -46, -3, 198, -18
DATA -2, -58, -9, -53, -47, -7, 91, -80, 11, -32, -34, 114, -101, 129, -201, 207, 53, 67, -2, 46, 34, 14, 201, 101, -49, -20, 1837, -11, 162, -53, 56, -9, -79, 27, -2, 92, 114, 1, 44, 49, 2
DATA 2, 3, 0, 0, 4, 349, 2, 1, 2, 11, -25, -2, 2, 13, 84, 8, 2, 0, 82, -71, -48, 51, 188, 1, 44, 0, 1, 1, -2, 145, 174, 4, -2, 1875, -6, 199, 12, 61, -2, 0, -10, -3, 8, 88, 1, 2, 77, 0, 4, 4
DATA 2, -1, 5, 332, -1, 3, 0, 5, 28, 5, -5, 12, 40, 13, 5, 2, 54, -37, -78, 207, 215, 7, 144, 0, 5, 2, 3, 247, 52, -31, -6, 1871, -5, -70, 6, 124, 1, 1, -12, 6, 210, 51, -5, 87, 21, -26, 1
DATA 2, 5, 9, 2, 312, -13, 5, -6, -25, 4, -57, -19, -2, 156, 18, 14, 0, 210, -121, -115, 95, 120, -8, 131, 1, -51, 2, -8, 219, 191, 24, -13, 1794, 41, 422, -23, -10, 15, 8, -47, 7, -1, 45, 5
DATA 83, -14, -9, -2, -2, 0, -7, 5, 380, 1, 4, -1, 13, -91, 7, 0, 40, 53, 17, 13, 0, 109, -26, -81, 87, 199, 4, 46, 0, 42, 0, 4, 224, 45, -6, -10, 1893, -10, 261, 13, 0, -1, -2, -5, -1, 55
DATA 703, 2, 32, 103, -26, -60, 5, 6, 23, -13, 347, 21, 2, 3, 1, -417, 2, -56, 18, -25, 44, 3, 0, -6, -58, -161, -106, 217, -6, 93, -1, 40, 12, 22, 1056, -21, -43, 2, 1804, -31, -238, 14, 12
DATA 13, -19, 100
DATA 16364, 24607, 28517, 15598, 19142, 22737, 18170, 23164, 17857, 18499, 22811, 21188, 58626, 20380, 17043, 19476, 19156, 16757, 18696, 28657, 24422, 22935, 18902, 20134, 20273, 28290
DATA 15242, 15704, 18039, 42831, 17913, 28907, 20037, 20000, 16532, 17514, 36718, 30426, 15362, 20133, 259017, 16457, 31451, 19954, 25142, 17422, 23317, 20090
DATA -64, -87, 7, -153, -16, 83, 24, 23, 12, -102, 1, 42, 50, -171, -97, 37, -64, -131, -7, 44, 10, -17, 67, -123, 374, 31, 0, -13, 24, -29, 26, -28, 32, 66, -9, -5, -73, -1, 24, -168, 3
DATA -13, -7, 19, 47, -41, -266, 15, -386, -47, 29, 11, -5, -44, 84, 9, 9, 137, 38, 20, 30, -6, 1, 50, 16, -11, -15, 8, 39, -16, 17, -14, -46, -7, 15, -71, 10, 22, -63, 20, -42, -21, 4, 37
DATA 28, -6, -49, 29, -31, -42, -15, 35, 41, -34, 29, -21, 51, -52, 21, -24, -24, 24, 5, 15, -47, -31, 19, 22, 16, 36, -61, 1, -58, -55, -12, -5, 24, -22, -66, -51, 262, -20, -51, -25, 43
DATA -25, -26, -13, 13, 61, -22, 11, 1, -1, 0, -112, 5, 11, 11, -12, -7, -17, -219, 9, 6, -100, 16, -35, -13, 26, 9, 23, -4, -37, 23, 13, -7, -85, -10, 15, 38, -31, -9, -1, 40, 0, 31, -12
DATA -55, -3, -29, -20, 21, 19, -23, 4, 22, 62, 0, 24, -32, -19, 8, 25, 1, -14, 121, 19, 4, -52, -21, -11, -40, 21, 7, -7, -15, -9, 8, 34, 31, 2, 2, -2, 74, -31, 46, 41, -90, 39, -8, 17, -40
DATA 13, 61, -9, -9, -31, 3, -6, 0, -30, -45, -10, -1, 12, 14, -6, -55, -36, 101, 31, -7, -28, -12, 4, 64, 50, 54, -41, 36, 34, -35, -3, -12, 13, -85, 3, -16, -58, 0, -6, -63, -19, -92, 7
DATA 23, 0, -44, -1, 42, 14, 20, 41, 63, 35, 12, 25, 38, 59, -83, 43, -19, -89, -9, -6, 12, 15, -26, -71, -41, 23, 10, 31, -18, -9, -113, 17, 55, 70, -198, 36, 68, -36, -10, -95, 77, 349
DATA -80, -110, -924, -85, -29, -19, 175, 62, 54, -33, -65, 194, -34, 72, 54, -6, 40, 34, -11, 0, -78, 45, 22, -46, -16, -37, 66, 7, -3, 27, -3, 5, 33, -29, -114, 63, -42, -10, -60, -29, 25
DATA -113, 16, 39, -17, 15, -18, -76, -1, 0, 3, -87, -64, 52, -26, -68, -26, 34, 49, -9, 51, -149, 10, -8, -3, 35, -80, -51, -95, -14, 42, -83, 20, -14, 31, -12, -9, 126, 17, 26, -32, -4, 2
DATA 39, 24, 30, -6, 0, -58, 30, 3, -55, 23, -17, 50, 184, -26, -31, -95, -16, 1, 51, 109, 11, 11, 15, -3, -7, -54, 28, 26, 55, 6, -60, -3, 14, 49, 17, -2, -35, 4, 24, 32, -40, 3, -43, 14
DATA -12, 50, 44, 44, -57, -1, -47, -16, 12, 2, -5, 9, 47, -1, 7, 18, -33, 8, 27, 10, 14, -63, -23, -40, 0, 11, 12, 7, -11, -27, 20, -71, -2, -16, 5, 1, 1, 218, -23, -16, 43, -5, 110, 8, -18
DATA -10, -4, -14, 52, 240, 60, -15, -79, 14, 181, 18, 38, 47, 74, 14, 23, -30, 29, -52, 72, 10, -37, -6, 25, -7, 35, 55, 39, -39, -19, 58, -17, 49, 39, 550, 2, -28, 39, 39, 15, -22, -8, 29
DATA 24, -43, -48, -7, 50, 76, -202, -8, 37, 28, -38, -1, 3, -384, 73, 166, -43, -32, -9, -13, -10, -14, 19, 0, 38, -19, 14, -25, 11, 16, -95, -6, 22, 3, 16, -7, -19, -168, 7, 107, 40, 1, 11
DATA -8, -9, -43, 8, 19, 81, 24, -19, 44, -49, -19, -50, 20, -2, 2, -2, 42, 26, -63, -4, 91, 14, -3, 59, 31, 10, -43, 18, 22, -54, -57, -27, -2, 13, 10, -5, 25, 7, -18, -19, 47, 39, -108, 34
DATA 83, 14, -15, -12, 39, 19, -23, 13, -19, 46, -15, -15, 36, 14, -14, -201, -55, 31, 54, -6, -38, -19, -209, 10, 28, -29, 30, -14, -40, 30, 24, 3, 32, -12, -3, 12, 22, -2, 18, -19, -33, 29
DATA -36, -42, 6, -18, -45, 80, 9, -37, 3, 26, 5, 10, -40, 33, 12, 14, 0, 7, -15, -36, 35, -3, -32, 14, 39, 22, 27, -6, 2, -5, -44, -29, -13, -19, -12, -78, 86, -27, 12, 262, -1, -3, 0, 15
DATA -9, 15, -2, -10, 17, -31, 3, -22, 40, 6, 62, 27, -327, 77, 193, -98, -25, -85, 195, 421, -202, -297, -803, 134, 77, -60, 143, 127, 130, -123, -77, 134, -106, 190, 93, 26, 8, 10, 35, 10
DATA 53, -20, 8, -5, 17, 1, -12, 16, -23, -67, 36, 20, 12, 33, 21, -19, -64, -10, -28, -1, -40, -224, -9, 139, 14, 102, -15, 106, -4, -17, 54, -206, -34, 32, -161, -136, -2, 36, -293, -46
DATA 25, 71, -12, -103, -80, 147, 91, -129, 32, -118, 105, 301, -96, -90, -95, 146, 128, -103, 195, 29, 28, -135, 6, -19, 10, 170, 50, -12, 37, -34, -33, 32, 27, 56, -42, -42, 43, 38, 14
DATA -39, -14, 28, 7, -29, 19, 21, 2, -25, -30, -44, -28, 19, 31, -36, -49, 35, -106, 45, -44, 17, 53, 39, 3, -43, -14, 26, -1, 1, 19, 27, -22, 86, -2, -20, 5, 13, 5, -17, -16, 41, 19, -5
DATA 17, -30, 32, 50, 34, -21, 32, 9, -4, 10, -28, 18, -7, -58, -3, -36, 78, 74, 16, 4, 2, -18, -2, 30, 12, -335, 11, 14, -16, 5, 9, 16, 11, -7, -183, -7, -23, 28, -12, -47, 57, 48, -11, 7
DATA 12, 10, -38, 103, -42, -38, -2, 46, 68, -31, 26, -18, -45, 17, -103, 67, -159, -36, 107, 110, -7, 30, 5, -7, 45, 59, 11, 1, -7, -56, -10, 26, -8, -5, 4, -34, -20, -1, 14, 55, 15, 9, 49
DATA -7, 15, 4, 8, 31, 0, 42, -32, -14, 11, -49, 5, -5, -13, 134, 14, 5, 15, -14, -6, 21, 13, -20, -8, -40, 21, -341, -1487, -1622, 903, 1261, -127, 1063, -39, 281, -415, 27, 1090, -1348
DATA -640, -685, -728, -1436, 935, -282, -1895, 69, -155, 78, 114, -10, -29, -2, 69, -6, -72, -11, 25, 42, 5, 5, 2, -7, 24, 13, -2, 26, -15, -22, -34, 8, -20, 8, -13, 27, 43, 15, -2, -28
DATA -45, 12, 54, -63, -57, 46, 38, 10, 9, 37, 62, -79, 28, 27, -158, 31, -81, -84, 19, -16, 7, 23, -8, -9, -27, 5, 24, -43, 10, -11, 2, -32, 29, 8, 80, 2, -26, 2, 21, 86, -3, 31, 42, -75
DATA 34, -15, -26, 52, -3, 18, -12, -99, 9, 6, 28, 7, 8, -15, -83, -48, 26, 36, 15, -39, -18, -51, -36, -43, 2, -11, 31, -25, -5, -26, 42, 67, 11, 28, -60, -19, -48, 12, 1, -34, 49, 15, 12
DATA -45, -22, -54, 256, -90, 7, -6, -117, -32, -141, -47, 2, 50, -6, -1, -21, 19, -28, -36, -2, -6, 22, -11, -14, 45, -186, 5, -23, -48, 5, -57, 4, 6, -2, 12, 2, -31, 2, 17, 14, -57, -14
DATA -15, -50, -70, 9, 35, 7, -67, 16, -125
DATA 8612, 2593, 3777, 4718, 6688, 5415, 2682, 3995, 2942, 5633, 3988, 5042, 5727, 1352, 3340, 3335, 4579, 4188, 5126, 5839, 6069, 3831, 1903, 2239
DATA -3, -23, 9, -134, 3, -46, 246, 25, 4, -69, 134, 165, 33, -77, -155, -200, -4, 22, -57, -71, 3, -21, 67, 104, 2, -7, 4, 18, -3, -28, 79, 39, -3, -40, -12, -96, -2, 59, -48, -9, -3, 110
DATA 91, 75, -2, 95, -17, 43, 0, 23, -122, 99, -1, -70, -105, 105, 14, -47, -71, -183, 1, 37, 66, 919, -23, -22, -112, -283, -5, -44, -131, -145, -1, -5, -83, 4, 9, 26, 28, 48, 2, 6, 64, 18
DATA -45, 24, -3, -13, 0, -7, 68, 1744, 78, -368, 43, 66
DATA -710, 1109, 1082, 1572