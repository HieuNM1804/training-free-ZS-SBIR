"""Check all 12 displayed pairs and export a compact still from the interactive page."""
from playwright.sync_api import sync_playwright
from .role_zexample_page import D as d, render

def check(w):
    assert (d/'role_zexample.html').read_bytes()==render()
    browser=w.chromium.launch(executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",headless=True)
    page=browser.new_page(viewport={'width':1170,'height':915})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((d/'role_zexample.html').resolve().as_uri())
    print(errors, page.locator('#headline').text_content(),page.locator('#rankTag').text_content())
    assert not errors
    for k in range(3):
        page.locator('[data-case]').nth(k).click()
        page.evaluate('window.scrollTo(0,0)')
        assert ['98,66%', '96,62%', '98,94%'][k] in page.locator('#headline').inner_text()
        print(page.locator('#headline').text_content(),page.locator('#score').text_content())
        for j in range(4):
            page.locator('#gallery button').nth(j).click()
            print(k,j,page.locator('#headline').text_content(), page.evaluate("Math.abs(total/c.scores[0][photo]-1)"))
            assert page.locator('#rows tr.sel').count()==1
            assert not errors,errors
    page.locator('[data-case]').first.click()
    page.locator('#search').fill('hammer')
    page.locator('#search').press('Enter')
    assert 'hammer' in page.locator('#termname').inner_text()
    page.locator('#topw').click()
    assert 'windmill' in page.locator('#termname').inner_text()
    assert '#120' in page.locator('#flows').inner_text()
    page.locator('#sort').select_option('q')
    assert 'hammer' in page.locator('#rows button').first.text_content()
    page.locator('#rows button').first.click()
    assert 'hammer' in page.locator('#termname').inner_text()
    page.locator('#sort').select_option('joint')
    page.locator('#topw').click()
    assert page.locator('#colA').inner_text()=='z sketch'
    for width in [320,390,655,800,1150]:
        page.set_viewport_size({'width':width,'height':906})
        page.evaluate('window.scrollTo(0,0)')

        print(width,page.evaluate('document.body.scrollWidth'))
        assert not page.evaluate('document.body.scrollWidth>window.innerWidth')
    print('errors',errors)
    assert not errors
    page.set_viewport_size({'width':1120,'height':1040})
    page.evaluate("""() => {
        choose(0);
        $('rankTag').textContent='Sketchy Ext-1   /   17.100 ảnh';
        document.querySelector('#overview h2').textContent='Bản vẽ cối xay gió được ghép với ảnh nào?';
        document.querySelector('#overview .between').classList.add('titleRow');
        const guide=document.createElement('div');
        guide.innerHTML='<div class="sum"><div><strong>Từ <span class="kw">windmill</span> đóng góp '+pct(prod[term]/total)+' điểm của cặp hạng 1</strong><br><small>Hai câu cùng chỉ một khái niệm. CLIP đo độ khớp của từng hình với câu tương ứng.</small></div></div>'+
         '<div class="pair"><div class="flow"><h3 class="a">Sketch &nbsp; · &nbsp; “a drawing of a windmill.”</h3>'+row('Cosine với câu',fmt(sk.L[term]/100,6))+row('Trọng số p',pct(sk.p[term],4))+row('Tọa độ z',number(sk.z[term],8))+'</div>'+
         '<div class="flow"><h3 class="b">Photo &nbsp; · &nbsp; “a photo of the windmill.”</h3>'+row('Cosine với câu',fmt(im.L[term]/100,6))+row('Trọng số p',pct(im.p[term],4))+row('Tọa độ z',number(im.z[term],8))+'</div></div>'+
         '<div class="eq"><strong>'+number(sk.z[term],8)+' × '+number(im.z[term],8)+' ≈ '+number(prod[term],8)+'</strong>Cộng '+number(total-prod[term],8)+' từ 33.120 mục còn lại. Tổng điểm xấp xỉ <b>'+number(total,7)+'</b>.</div>';
        $('overview').append(guide);
        $('story').textContent='Ảnh cối xay gió đứng đầu theo z chỉ xếp hạng 350 theo B1. B1 chọn chuông gió ở hạng 1. Ảnh nguồn là bức ảnh người vẽ nhìn theo.';
    }""")
    page.add_style_tag(content='.titleRow h2{font-size:27px}.sum strong{font-size:23px}.sum{display:block}.panel{border-radius:0}.photo{cursor:default}.sum small{font-size:15px}')
    page.locator('#overview').screenshot(path=str(d/'role_zexample.png'))
    browser.close()


if __name__=='__main__':
    with sync_playwright() as w:
        check(w)
