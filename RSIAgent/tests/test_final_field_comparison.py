import pytest
from mam.final_field_comparison import candidate_property,adjudicate


def test_unsupported_is_not_refuted_and_transferred_preference_is_not_proof():
    assert adjudicate(0,0,0,0)=='UNKNOWN'
    assert adjudicate(0,1,0,1)=='CURRENT_VALUE_REFUTED'
    assert adjudicate(0,.5,0,0)=='REFUTATION_PREFERRED_NOT_PROVEN'
    assert adjudicate(1,0,1,0)=='CURRENT_VALUE_SUPPORTED'
    assert adjudicate(1,1,1,1)=='CONFLICT'
    assert adjudicate(1,0,1,0,False)=='FINAL_VALUE_DIFFERS_NOT_ASSESSED'


def test_control_convention_does_not_search_other_rows_by_value():
    assert candidate_property('detail-receipt-amount')=='receiptAmount'
    assert candidate_property('per-diem-start-date')=='startDate'
    assert candidate_property('dataset.field:analysis')=='analysis'
    with pytest.raises(ValueError):candidate_property('arbitrary')
