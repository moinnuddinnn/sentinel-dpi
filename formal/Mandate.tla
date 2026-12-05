---- MODULE Mandate ----
EXTENDS Naturals, FiniteSets
CONSTANTS Tokens, Limit
VARIABLES active, issued, used, spent
vars == <<active, issued, used, spent>>
Init == /\ active = TRUE /\ issued = {} /\ used = {} /\ spent = 0
Issue(t) == /\ active /\ t \notin issued /\ issued' = issued \cup {t}
            /\ UNCHANGED <<active, used, spent>>
Consume(t) == /\ active /\ t \in issued /\ t \notin used /\ spent < Limit
              /\ used' = used \cup {t} /\ spent' = spent + 1
              /\ UNCHANGED <<active, issued>>
Revoke == /\ active /\ active' = FALSE /\ UNCHANGED <<issued,used,spent>>
Next == Revoke \/ (\E t \in Tokens : Issue(t) \/ Consume(t))
Spec == Init /\ [][Next]_vars
Budget == spent <= Limit /\ Cardinality(used) = spent /\ used \subseteq issued
RevocationSafety == [][~active => UNCHANGED spent]_vars
====

