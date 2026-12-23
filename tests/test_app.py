from streamlit.testing.v1 import AppTest

def test_dashboard_pages():
    at=AppTest.from_file('app.py',default_timeout=30).run()
    assert not at.exception
    at.sidebar.radio[0].set_value('人工模擬與模型比較').run()
    assert not at.exception
    assert len(at.metric)==2
    at.sidebar.radio[0].set_value('歷史紀錄').run()
    assert not at.exception
