import pytest
from monitor.collector import parse_ping_rtt, validate_target, rates_kbps, ProbeSampler, ping_once

@pytest.mark.parametrize('output,expected',[
    ('Reply from 127.0.0.1: bytes=32 time<1ms TTL=128', .5),
    ('回覆自 127.0.0.1: 位元組=32 時間=3ms TTL=128', 3.),
    ('64 bytes from 1.1.1.1: time=12.5 ms',12.5),
    ('Request timed out.',None),
    ('Reply from 192.168.0.1: Destination host unreachable.',None),
])
def test_parse_ping(output,expected):
    assert parse_ping_rtt(output)==expected

@pytest.mark.parametrize('bad',['https://example.com','foo bar','-n','a;ping',''])
def test_invalid_target(bad):
    with pytest.raises(ValueError): validate_target(bad)

def test_rates():
    assert rates_kbps((100,200),(1100,2200),2)==(4.,8.)
    assert rates_kbps(None,(1,2),2)==(None,None)
    assert rates_kbps((200,200),(100,300),2)==(None,None)

def test_rolling_loss_and_no_ping():
    samples=iter([(10.,'reply'),(None,'no_reply'),(None,'ping_unavailable'),(20.,'reply')])
    sampler=ProbeSampler('localhost',ping=lambda *_:next(samples),counters=lambda *_:(100,100))
    assert sampler.sample()['loss_pct']==0
    assert sampler.sample()['loss_pct']==50
    third=sampler.sample()
    assert third['loss_pct']==50 and third['loss_count']==2
    assert sampler.sample()['loss_pct']==pytest.approx(100/3)

def test_loss_window():
    samples=iter([(None,'no_reply')]+[(20.,'reply')]*20)
    sampler=ProbeSampler('127.0.0.1',ping=lambda *_:next(samples),counters=lambda *_:(100,100))
    rows=[sampler.sample() for _ in range(21)]
    assert rows[19]['loss_pct']==5
    assert rows[20]['loss_pct']==0
