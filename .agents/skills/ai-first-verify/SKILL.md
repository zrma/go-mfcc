---
name: ai-first-verify
description: 변경을 검증하거나 완료를 보고할 때 연결된 native 검증을 실행하고 요청 시나리오와 증거를 대조한다. ai-first verification profile이 설치된 저장소에 사용하며 일반 질의나 계획만 요청한 경우 검증 실행으로 확대하지 않는다.
---

# Change verification

사용자가 원한 결과와 실제 검증 범위를 연결한다. 공통 runtime은 실행 결과를 처리하고,
repository의 native runner와 acceptance 자료는 제품별 판단 근거를 제공한다.

일반 변경은 통합 대상의 변경 전 전체 커밋 ID로 `--plan --base <sha>`를 확인하고
같은 기준으로 `--run --base <sha>`를 실행한다. 여러 커밋 전체를 포함한다.
`scoped_passed`는 정해진 범위만 통과했다는 뜻이다. `scope.excluded`와 중단된
검사를 구분한다. 릴리스, 기준 불명과 전체 검사는 `--base`를 생략한다.
여러 저장소를 갱신할 때도 무거운 로컬 검사는 하나씩 진행한다.

1. `python3 .ai-first/verify.py --plan`으로 연결을 확인한다. unbound이면 후보의 native
   명령·모드와 side effect를 읽고 현재 권한 안의 entrypoint를 `--bind ID`로 연결한다.
   binding 변경 뒤 pinned framework로 render한다. native 명령 목록을 다시 복제하지 않는다.
2. `python3 .ai-first/verify.py --run`을 실행한다. 좁은 작업은 `--select ID`, 결과 보존은
   `--output <private-report>`를 사용한다. output은 repository 밖의 새 파일이어야 한다.
3. 사람이 읽는 결과에는 `--summary`를 사용한다. 전체 판정, 실패·미실행 범위와 필요한 후속 조치를 먼저 알린다.
   check별 status, coverage와 native 출력의 test count/skip을 읽는다. 내부 skip을 exit 0으로
   숨기는 runner의 passed를 full gate로 보고하지 않는다. `not_run`은 실행 당시의 `--select` 목록과
   앞선 `interrupted` 여부를 대조해 의도한 제외와 중단으로 놓친 검사를 구분한다.
   소스가 바뀌면 `stale`이 우선하므로 변경 후 다시 검증한다. 소스가 그대로이면
   수동으로 선택한 검사가 모두 통과해도 미선택 검사가 남을 때 전체는 `incomplete`이고 종료 코드는 1이다.
   선택 범위의 통과와 남은 범위를 함께 보고하고, 완료에 필요한 누락 검사를
   실행한다. 전체 통과가 필요하면 선택 없이 다시 실행한다.
4. 기존 결과는 `--report <private-report>`로 source와 binding freshness를 확인한다.
   ignored dependency, 외부 상태와 실행 환경의 동일성은 이 검사로 보증하지 않는다.
5. native spec의 acceptance와 coverage를 대조하고, runner 밖의 사용자 시나리오는 기존
   browser/live/artifact 검사로 보완한다. 미검증과 기능 미충족을 구분해 보고한다.

조건에 따라 결과가 달라지는 변경은 같은 사례에서 해당 조건만 바꿔 비교한다.
각 조건에서 기대하는 결과를 먼저 정하고, 문제가 발생한 경우와 기존 동작을 유지해야
하는 경우를 함께 확인한다. 한쪽만 확인했다면 확인한 조건과 남은 조건을 구분한다.

임시 자원 정리 동작을 바꿨다면 격리된 테스트에서 이번 실행이 만든 자원과
미리 준비한 보존 대상을 식별자로 구분한다. 정상 종료와 지원하는 실패 경로에서
정리할 자원이 사라지고 보존 대상의 내용이 유지되는지 확인한다. 디버깅용 보존 모드가
있다면 그때 남아야 하는 자원도 확인한다. 전체 개수가 같아도 대상이 바뀌면 실패다.

다른 프로젝트를 참고했다면 새 파일과 변경된 사용자 문서, 예제, 배포 산출물을 읽는다.
참고처가 공개돼 있어도 이름, 링크, 고유 문구와 작업 경위가 따라왔는지 확인한다.
README의 라이선스 안내는 실제 포함한 구성 요소와 대조한다. 단순 참고 설명은 제거하고
실제 재사용에 필요한 고지는 지정된 위치에 보존한다. 생성물에서 발견하면 원본을 고쳐
다시 생성한 뒤 확인한다.

## Framework update 검증

framework pin이나 generated output을 갱신하는 작업에는 pin이 가리키는 source의
`ai-first check`로 생성 결과를 대조하고, 소비 저장소에서 `python3 .ai-first/check.py`로
생성물과 lock을 독립 검증한다. 제품 검증은 해당 native gate로 실행한다. 연결된
runner가 빠른 모드라면 그 모드의 coverage를 그대로 보고하고, 저장소가 이번 변경에
요구하는 full 또는 release gate를 실행한다.
출고가 범위에 있으면 framework release source와 소비 저장소의 실제 원격 head를 각각
기록하고, CI 결과는 각 검증 대상 revision과 대조한다.

VCS 마감 프로필이 있으면 native 검사와 세션 종료 결과를 따로 확인한다. 여러 저장소를
처리할 때는 각 저장소의 세션과 완료 후보를 짝지어 확인하고, 실패한 작업은 원래 세션으로
재개한다. 잔여물 진단 방법과 보존 판정은 설치된 VCS 프로필을 따른다.

## Binding

`.ai-first/verification.toml`은 아래와 같은 작은 adapter다. `argv`는 shell 문자열이
아닌 argument 배열이며 저장소 루트에서 실행된다. 기본 timeout은 300초다.
기존 native 모드·선택 옵션은 해당 runner의 계약을 따른다.

```toml
schema_version = 1

[[checks]]
id = "native-check"
argv = ["sh", "scripts/check.sh"]
coverage = ["Repository native local gate"]
timeout_seconds = 300
skip_exit_codes = [77]
```

skip exit code는 runner가 실제 정의한 경우에만 지정한다. 없는 것을 추정하지 않는다.
runtime은 passed, failed, skipped, unavailable, timeout, interrupted와 not_run을
구분한다. 범위 제외 외에 하나라도 passed가 아니면 전체 결과는 incomplete이며, source 변경은 stale이다.
완료 조건의 의미, external write 권한, human acceptance와 lifecycle closeout은 기존
repository 계약이 소유한다.
