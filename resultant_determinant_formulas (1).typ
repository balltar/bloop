#set document(title: "Determinantal Resultant Formulas from Weyman Complexes", author: "")
#set page(margin: 1in)
#set text(size: 11pt)
#set heading(numbering: "1.")

#let Sym(n) = $S_#(n) F$
#let Div(n) = $D_#(n) F^*$
#let Lam(n) = $\bigwedge^#(n) W$

= Determinantal Resultant Formulas from Weyman Complexes

This note records the single-map determinant formulas for resultants that came up in the discussion.  It is meant as a compact working reference: the maps, the degree ranges, and the sizes.

Throughout, let

$ dim F = l+1, \qquad dim W = l+1, $

and let

$ f_0, dots, f_l in S_d F $

be the homogeneous forms.  Fix a basis

$ W = angle.l e_0, dots, e_l angle.r $

and write

$ Omega = e_0 wedge dots wedge e_l in wedge^(l+1) W. $

For each $i$, set

$ Omega_i = (-1)^i e_0 wedge dots wedge hat(e_i) wedge dots wedge e_l in wedge^l W. $

The determinant formulas below are built from three operations.

== Universal operations

=== Multiplication block

$ mu: S_a F tensor W -> S_(a+d) F, \qquad h tensor e_i |-> h f_i. $

In monomial bases this is the ordinary coefficient matrix of multiplication by the forms $f_i$.

=== Koszul-contraction block

$ kappa: D_b F^* tensor wedge^(l+1) W -> D_(b-d) F^* tensor wedge^l W $

is given by

$ eta tensor Omega |-> sum_i (f_i \lrcorner eta) tensor Omega_i. $

Terms with negative divided-power degree are omitted.

=== Morley / Jacobian contraction block

There is a Morley tensor $J_f$ of degree $(l+1)(d-1)$.  In the low-dimensional cases it specializes to familiar objects:

- for $l=1$, $J_f$ is the Bezoutian;
- for $l=2$, $J_f$ is represented by the Jacobian determinant;
- for larger $l$, it is the corresponding Morley form.

Contraction by $J_f$ gives maps of the form

$ eta |-> eta \lrcorner J_f. $

Thus every displayed determinant map has the schematic form

$ (eta Omega, h) |-> ( kappa(eta Omega),\; eta \lrcorner J_f + mu(h) ). $

Some endpoint formulas have no $h$ term or no $kappa$ term.

= The case $l=1$: two variables, two forms

Here $dim F=2$, $W = angle.l e_0,e_1 angle.r$, and $Omega=e_0 wedge e_1$.

Let

$ f_0, f_1 in S_d F. $

The Bezoutian is

$ B(x,y;u,v) = (f_0(x,y) f_1(u,v) - f_1(x,y) f_0(u,v)) / (x v - y u). $

It lies in $S_(d-1)F tensor S_(d-1)F$, or equivalently gives coefficient maps

$ B_a: D_a F^* -> S_(2d-2-a)F. $

== 1. Sylvester formula

$ S_(d-1)F tensor W -> S_(2d-1)F. $

The map is

$ h_0 tensor e_0 + h_1 tensor e_1 |-> h_0 f_0 + h_1 f_1. $

Size:

$ 2d times 2d. $

This is the classical Sylvester matrix.

== 2. Hybrid Sylvester--Bezout family

For $d <= m <= 2d-2$:

$ D_(2d-2-m)F^* tensor wedge^2 W \oplus S_(m-d)F tensor W -> S_m F. $

The map is

$ eta Omega \oplus (h_0 e_0 + h_1 e_1)
  |-> B_(2d-2-m)(eta) + h_0 f_0 + h_1 f_1. $

Size:

$ (m+1) times (m+1). $

Endpoint sizes:

$ m=d: d+1, \qquad m=2d-2: 2d-1. $

== 3. Pure Bezout formula

$ D_(d-1)F^* tensor wedge^2 W -> S_(d-1)F. $

The map is

$ eta Omega |-> B_(d-1)(eta). $

Size:

$ d times d. $

This is the classical Bezout matrix.

== 4. Lower hybrid family

For $0 <= m <= d-2$:

$ D_(2d-2-m)F^* tensor wedge^2 W
  -> D_(d-2-m)F^* tensor W \oplus S_m F. $

The map is

$ eta Omega |-> ((f_0 \lrcorner eta)e_1 - (f_1 \lrcorner eta)e_0,\; B_(2d-2-m)(eta)). $

Size:

$ (2d-1-m) times (2d-1-m). $

== 5. Dual Sylvester formula

$ D_(2d-1)F^* tensor wedge^2 W -> D_(d-1)F^* tensor W. $

The map is

$ eta Omega |-> (f_0 \lrcorner eta)e_1 - (f_1 \lrcorner eta)e_0. $

Size:

$ 2d times 2d. $

= The case $l=2$: three variables, three forms

Here $dim F=3$, $W = angle.l e_0,e_1,e_2 angle.r$, and

$ Omega=e_0 wedge e_1 wedge e_2. $

Let

$ f_0,f_1,f_2 in S_dF. $

For $l=2$, the Morley tensor is represented by the Jacobian determinant

$ J_f = det( (partial f_i)/(partial x_j) ) in S_(3d-3)F, $

up to the usual scalar convention depending on divided powers.

== 1. Upper endpoint A

$ D_(d-2)F^* tensor wedge^3 W \oplus S_(d-1)F tensor W -> S_(2d-1)F. $

The map is

$ eta Omega \oplus sum_i h_i e_i |-> eta \lrcorner J_f + sum_i h_i f_i. $

Size:

$ binom(2d+1,2) times binom(2d+1,2). $

For $d=2$, this is $10 times 10$.

== 2. Upper endpoint B

$ D_(d-1)F^* tensor wedge^3 W \oplus S_(d-2)F tensor W -> S_(2d-2)F. $

The map is the same:

$ eta Omega \oplus sum_i h_i e_i |-> eta \lrcorner J_f + sum_i h_i f_i. $

Size:

$ binom(2d,2) times binom(2d,2). $

For $d=2$, this is $6 times 6$.

== 3. Middle family

For $d <= m <= 2d-3$:

$ D_(3d-3-m)F^* tensor wedge^3 W \oplus S_(m-d)F tensor W
  -> D_(2d-3-m)F^* tensor wedge^2 W \oplus S_m F. $

The map is

$ eta Omega \oplus h |->
  ( sum_i (f_i \lrcorner eta) Omega_i,\; eta \lrcorner J_f + mu(h) ). $

This is the fundamental three-variable Weyman--Jouanolou family.

Size:

$ [ binom(m+2,2) + 3 binom(2d-1-m,2) ]
  times
  [ binom(m+2,2) + 3 binom(2d-1-m,2) ]. $

For $d=2$, this range is empty.

== 4. Lower endpoint A

$ D_(2d-2)F^* tensor wedge^3 W -> D_(d-2)F^* tensor wedge^2 W \oplus S_(d-1)F. $

The map is

$ eta Omega |-> ( sum_i (f_i \lrcorner eta) Omega_i,\; eta \lrcorner J_f ). $

Size:

$ binom(2d,2) times binom(2d,2). $

For $d=2$, this is $6 times 6$.

== 5. Lower endpoint B

$ D_(2d-1)F^* tensor wedge^3 W -> D_(d-1)F^* tensor wedge^2 W \oplus S_(d-2)F. $

The map is

$ eta Omega |-> ( sum_i (f_i \lrcorner eta) Omega_i,\; eta \lrcorner J_f ). $

Size:

$ binom(2d+1,2) times binom(2d+1,2). $

For $d=2$, this is $10 times 10$.

== The special case $l=2,d=2$

Let $f_0,f_1,f_2$ be quadrics in $x,y,z$ and let

$ J_f = det( (partial f_i)/(partial x_j) ) in S_3F. $

The middle family is empty.  The four determinant formulas have sizes

$ 10, 6, 6, 10. $

The first $10 times 10$ formula is

$ D_0 tensor wedge^3W \oplus S_1F tensor W -> S_3F $

and its columns are

$ J_f,\; x f_0, y f_0, z f_0,\; x f_1, y f_1, z f_1,\; x f_2, y f_2, z f_2. $

The first $6 times 6$ formula is

$ D_1 tensor wedge^3W \oplus W -> S_2F $

and its columns are

$ partial_x J_f, partial_y J_f, partial_z J_f, f_0, f_1, f_2, $

again up to divided-power scalar conventions.

The dual $6 times 6$ and $10 times 10$ formulas are obtained by replacing multiplication columns with Koszul-contraction rows and keeping the appropriate contraction of $J_f$.

= The case $l=3$

Here $dim F=4$, $dim W=4$, and

$ Omega=e_0 wedge e_1 wedge e_2 wedge e_3. $

There are exactly three single-map determinant formulas.

All have the same universal form:

$ eta Omega \oplus h |->
  ( sum_i (f_i \lrcorner eta) Omega_i,\; eta \lrcorner J_f + mu(h) ). $

== 1. Degree $m=2d-1$

$ D_(2d-3)F^* tensor wedge^4W \oplus S_(d-1)F tensor W
  -> D_(d-3)F^* tensor wedge^3W \oplus S_(2d-1)F. $

== 2. Degree $m=2d-2$

$ D_(2d-2)F^* tensor wedge^4W \oplus S_(d-2)F tensor W
  -> D_(d-2)F^* tensor wedge^3W \oplus S_(2d-2)F. $

== 3. Degree $m=2d-3$

$ D_(2d-1)F^* tensor wedge^4W \oplus S_(d-3)F tensor W
  -> D_(d-1)F^* tensor wedge^3W \oplus S_(2d-3)F. $

= Exceptional higher-dimensional cases

== $l=4,d=2$

There are two determinant formulas.

$ D_2F^* tensor wedge^5W \oplus S_1F tensor W
  -> wedge^4W \oplus S_3F. $

Size: $40 times 40$.

$ D_3F^* tensor wedge^5W \oplus W
  -> D_1F^* tensor wedge^4W \oplus S_2F. $

Size: $40 times 40$.

== $l=4,d=3$

There is one determinant formula.

$ D_5F^* tensor wedge^5W \oplus S_2F tensor W
  -> D_2F^* tensor wedge^4W \oplus S_5F. $

Size: $210 times 210$.

== $l=5,d=2$

There is one determinant formula.

$ D_3F^* tensor wedge^6W \oplus S_1F tensor W
  -> D_1F^* tensor wedge^5W \oplus S_3F. $

Size: $126 times 126$.

= Dimension checks

For $dim F=l+1$,

$ dim S_rF = dim D_rF^* = binom(r+l,l). $

Also

$ dim wedge^a W = binom(l+1,a). $

Thus a proposed formula

$ D_A tensor wedge^(l+1)W \oplus S_B tensor W
  -> D_C tensor wedge^lW \oplus S_m $

is square exactly when

$ binom(A+l,l) + (l+1) binom(B+l,l)
  = (l+1) binom(C+l,l) + binom(m+l,l). $

This identity is the quick check behind all the displayed formulas.

= Summary table

#table(
  columns: (auto, auto, auto),
  [case], [formulas], [typical sizes],
  [$l=1$], [five Sylvester/Bezout families], [$2d$, $m+1$, $d$, $2d-1-m$, $2d$],
  [$l=2$], [five Weyman/Jouanolou families], [$binom(2d+1,2)$, $binom(2d,2)$, middle, $binom(2d,2)$, $binom(2d+1,2)$],
  [$l=3$], [three endpoint formulas], [degree-dependent],
  [$l=4,d=2$], [two formulas], [$40$],
  [$l=4,d=3$], [one formula], [$210$],
  [$l=5,d=2$], [one formula], [$126$],
)

= Practical takeaway

The single-map determinant formulas are sparse and structured.  To write any of them in monomial bases:

+ choose monomial bases for the relevant $S_rF$ and divided-power bases for $D_rF^*$;
+ build multiplication matrices for the maps $h |-> h f_i$;
+ build contraction matrices for $eta |-> f_i \lrcorner eta$;
+ build the Morley/Jacobian tensor $J_f$;
+ fill the remaining block by $eta |-> eta \lrcorner J_f$.

The determinant of the resulting square matrix is the resultant, up to sign and the scalar convention used for divided powers / Jacobians.
