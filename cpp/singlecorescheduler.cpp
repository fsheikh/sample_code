#include <iostream>
#include <cstddef>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>

using namespace std;
constexpr size_t MAX_TASKS {10};
constexpr size_t MAX_SCHED_MICROSECONDS = 20;

struct Task {
    int32_t m_id;
    uint32_t m_periodMs;
    uint32_t m_delayMs;
    bool periodic;
    function<void()> m_cb;
    uint32_t m_nextRunMs = 0;
};

class Scheduler {
public:
    Scheduler() {
        m_tasks.reserve(MAX_TASKS);
    }


    void schedule() {
        for (auto it = m_tasks.begin(); it != m_tasks.end(); ) {
            if (it->m_nextRunMs <= m_currentTime) {
                it->m_cb();
                if (it->periodic) {
                    it->m_nextRunMs = m_currentTime + it->m_periodMs;
                    ++it;
                } else {
                    it = m_tasks.erase(it);   // erase returns iterator to next element
                }
            } else {
                ++it;
            }
        }
        ++m_currentTime;
    }
    bool add_task(Task& task) {
        if (m_tasks.size() == MAX_TASKS) {
            cerr << "No more room for new tasks in the scheduler" << endl;
            return false;
        } else {
            Task t = task;
            task.m_nextRunMs = m_currentTime + task.m_delayMs;
            m_tasks.push_back(t);
        }
        return true;
    }

    void clear() { m_tasks.clear(); }

private:
    vector<Task> m_tasks;
    uint32_t m_currentTime {0};
};

int main() {

    Task t1 {0, 0, 1, false, [](){ cout << "Thread 1 executed" << endl; }};
    Task t2 {1, 5, 1, true, [](){ cout << "Thread 2 executed" << endl; }};

    Scheduler sched;
    sched.add_task(t1);
    sched.add_task(t2);

    size_t schedCount = 0;

    while (schedCount < MAX_SCHED_MICROSECONDS) {
        schedCount++;
        sched.schedule();
        this_thread::sleep_for(chrono::milliseconds(1));
        cout << "Sched loop count=" << schedCount << endl;
    }

    cout << "Program ending!" << endl;
    return 0;
}