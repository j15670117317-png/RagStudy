import logging
import time
from collections import deque
from typing import Deque

_REQUEST_QUEUE:Deque[float] = deque()

def rpm_limit(windows_size,windows_second):
    """
    限制api的rpm
    从两方面入手：1.窗口内请求是不是大于限制 2.窗口内有没有过期请求
    Args:
        windows_size: 流量窗口大小
        windows_second: 流量窗口时间

    Returns:

    """
    cur_time = time.time()
    while _REQUEST_QUEUE and cur_time - _REQUEST_QUEUE[0] >= windows_second:
        _REQUEST_QUEUE.popleft()

    if len(_REQUEST_QUEUE) >= windows_size:
        #计算等待时间：需要等待至下一分钟的到来
        sleep_duration = windows_second - (cur_time - _REQUEST_QUEUE[0])
        logging.info(f'rpm limit, sleep {sleep_duration} seconds')
        time.sleep(sleep_duration)
        #阻塞后更新时间，存入队列中
        cur_time = time.time()
        while _REQUEST_QUEUE and cur_time - _REQUEST_QUEUE[0] >= windows_second:
            _REQUEST_QUEUE.popleft()

    _REQUEST_QUEUE.append(cur_time)



