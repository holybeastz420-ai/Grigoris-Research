# Written BEFORE running, 2 Jan
Idea: two-sided guidance rewards any image the classifier cannot decide on. A blank, a stub or a double is also undecidable. So the model takes the cheapest one.
Test: same denoisers, same data. Change ONLY the classifier: add a third class 'broken' made by damaging TRAINING images (blank, cut, doubled, faded). No in-between image is ever shown.
Guidance still pushes log p(A)+log p(B), which now also pushes away from 'broken'.
Predictions: position 0% -> clearly above 0 (>=20%). rotation strict full-length 0-1% -> up. length (control) stays >=70% at some weight without choosing it on position.
If position stays ~0 the explanation is not enough and I should not recommend it.
